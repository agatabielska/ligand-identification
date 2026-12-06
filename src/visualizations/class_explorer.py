"""Class Explorer: inspect canonical 2D/3D chemistry, Kabsch-aligned galleries, and interactive confusion analysis."""

from __future__ import annotations

import base64
import html as html_lib
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualizations.chemistry import (
    AlignedLigand,
    apply_rigid_transform_to_cloud,
    apply_rigid_transform_to_ligand,
    compute_rigid_co_orientation,
    orient_structure_to_cloud,
)
from src.visualizations.data_index import (
    CLOUD_SPEC_BY_KEY,
    CLOUD_SPECS,
    CloudData,
    DatasetCatalog,
)
from src.visualizations.predictions_index import PredictionsCatalog, load_predictions_catalog
from src.visualizations.ui_common import (
    compute_structure_overlap_metrics,
    element_legend_html as _element_legend_html,
    get_2d_svg_cached,
    get_aligned_ligand,
    get_ccd_structure_cached,
    get_cloud_cached,
    get_dataset_catalog,
    get_pdb_structure_cached,
    get_predictions_catalog,
    hover_stat_line as _hover_stat_line,
    mol_stats_row as _mol_stats_row,
    rank_class_exemplars_by_similarity,
)
from src.visualizations.viewer_builder import build_viewer_html

try:
    st.set_page_config(layout="wide", page_title="Class Explorer", page_icon="🔬")
except st.errors.StreamlitAPIException:
    pass

CE_CLOUD_OPTIONS: list[tuple[str, str]] = [
    ("no_threshold", "NoThreshold"),
    ("thresholded", "Thresholded"),
    ("thresholded_uniform", "TU"),
    ("thresholded_probabilistic", "TP"),
    ("unthresholded_probabilistic", "UP"),
    ("none", "Molecule Only"),
]
CE_CLOUD_KEYS: list[str] = [k for k, _ in CE_CLOUD_OPTIONS]
CE_CLOUD_LABELS: dict[str, str] = dict(CE_CLOUD_OPTIONS)
DATASET_CODE_TO_CLOUD_KEY = {
    "TU": "thresholded_uniform",
    "TP": "thresholded_probabilistic",
    "UP": "unthresholded_probabilistic",
}


def _ensure_ce_cloud_state() -> str:
    cur = st.session_state.setdefault("ce_cloud_key", "thresholded")
    if cur not in CE_CLOUD_LABELS:
        cur = "thresholded"
        st.session_state["ce_cloud_key"] = cur
    st.session_state.setdefault("ce_cloud_sidebar", cur)
    return cur


def _sync_ce_cloud(source_key: str) -> None:
    val = st.session_state.get(source_key)
    if val in CE_CLOUD_LABELS:
        st.session_state["ce_cloud_key"] = val
        st.session_state["ce_cloud_sidebar"] = val


def _set_ce_cloud(ckey: str) -> None:
    if ckey in CE_CLOUD_LABELS:
        st.session_state["ce_cloud_key"] = ckey
        st.session_state["ce_cloud_sidebar"] = ckey


def _jump_to_class(target_cls: str) -> None:
    st.session_state["ce_selected_class"] = target_cls


def _select_all_perf_datasets() -> None:
    for d in ("TU", "TP", "UP"):
        st.session_state[f"ce_ds_{d}"] = True


def _dataset_switcher_bar(widget_key: str, label: str = "Active point-cloud dataset (synced with sidebar)") -> str:
    """Render an inline row of dataset buttons synchronized with the sidebar."""
    cur = _ensure_ce_cloud_state()
    st.caption(label)
    cols = st.columns(len(CE_CLOUD_OPTIONS))
    for col, (ckey, clbl) in zip(cols, CE_CLOUD_OPTIONS):
        is_active = ckey == cur
        tip = (
            f"Switch to {CLOUD_SPEC_BY_KEY[ckey].label} across the gallery and sidebar"
            if ckey in CLOUD_SPEC_BY_KEY
            else "Show chemical structure only (no point cloud)"
        )
        col.button(
            clbl,
            key=f"{widget_key}_{ckey}",
            type="primary" if is_active else "secondary",
            width="stretch",
            help=tip,
            on_click=_set_ce_cloud,
            args=(ckey,),
        )
    return st.session_state["ce_cloud_key"]


def _set_dlg_cloud(state_key: str, ckey: str) -> None:
    st.session_state[state_key] = ckey


@st.dialog("Class vs. Confused Class — Error Example Comparison", width="large")
def open_class_confusion_dialog(
    class_a: str,
    class_b: str,
    error_records: list[dict[str, Any]],
    viewer_options: dict[str, Any],
    catalog: DatasetCatalog,
    preds: PredictionsCatalog,
    pred_objective: str,
) -> None:
    """Compare true class_a against confused class_b across all real error examples with full stats."""
    top_l, top_r = st.columns([3.0, 1.2])
    top_l.markdown(f"### `{class_a}` (True Class) vs. `{class_b}` (Predicted / Confused As)")
    if top_r.button(
        f"🔬 Show class `{class_b}`",
        key=f"dlg_show_cls_{class_a}_{class_b}",
        width="stretch",
        help=f"Close this popout and open `{class_b}` in the Class Explorer.",
    ):
        st.session_state["_ce_pending_class"] = class_b
        st.rerun(scope="app")

    is_rare_b = class_b.lower() == "rare"
    selected_err: dict[str, Any] | None = None
    misclassified_sid: str | None = None

    if error_records:
        # Filter error examples by Model, Dataset, and optional ligand search
        avail_models = sorted({r["model"] for r in error_records})
        avail_datasets = [d for d in ("TU", "TP", "UP") if any(r["dataset"] == d for r in error_records)]
        flt1, flt2, flt3 = st.columns([1.2, 1.0, 1.3])
        f_model = flt1.selectbox(
            "Filter by model",
            ["All"] + avail_models,
            index=0,
            key=f"dlg_flt_model_{class_a}_{class_b}",
            help="Narrow error examples to a specific neural network architecture.",
        )
        f_ds = flt2.selectbox(
            "Filter by dataset",
            ["All"] + avail_datasets,
            index=0,
            key=f"dlg_flt_ds_{class_a}_{class_b}",
            help="Narrow error examples to a specific point-cloud dataset (TU, TP, or UP).",
        )
        f_query = flt3.text_input(
            "Search error ligand",
            placeholder="e.g. 5FWK, 7X3U",
            key=f"dlg_flt_q_{class_a}_{class_b}",
            help="Filter error examples by filename or PDB ID substring.",
        ).strip().lower()

        filtered_errors = [
            r
            for r in error_records
            if (f_model == "All" or r["model"] == f_model)
            and (f_ds == "All" or r["dataset"] == f_ds)
            and (not f_query or f_query in r["sample_id"].lower())
        ]

        if not filtered_errors:
            st.warning("No error examples match the current Model / Dataset / Search filters.")
        else:
            err_idx = st.selectbox(
                f"Error example ({len(filtered_errors):,} of {len(error_records):,} errors where `{class_a}` → `{class_b}`)",
                options=list(range(len(filtered_errors))),
                format_func=lambda i: (
                    f"{filtered_errors[i]['sample_id']} — {filtered_errors[i]['model']} ({filtered_errors[i]['dataset']}) · "
                    f"{filtered_errors[i]['certainty']*100:.1f}% certainty for {class_b} · true rank #{filtered_errors[i]['true_rank']}"
                ),
                key=f"dlg_err_pick_{class_a}_{class_b}_{f_model}_{f_ds}_{f_query}",
                help="Switch between all matching test ligands of this class that were misclassified as the target error class.",
            )
            selected_err = filtered_errors[err_idx]
            misclassified_sid = selected_err["sample_id"]

            # Full statistics bar for the chosen error example
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Model · Dataset",
                f"{selected_err['model']} · {selected_err['dataset']}",
                help="The specific model architecture and point-cloud dataset on which this misclassification occurred.",
            )
            m2.metric(
                f"Certainty ({class_b})",
                f"{selected_err['certainty']*100:.1f}%",
                help=f"Model's softmax probability assigned to its #1 predicted class (`{class_b}`).",
            )
            m3.metric(
                f"True Rank ({class_a})",
                f"#{selected_err['true_rank']}",
                help=f"1-based position of the true class (`{class_a}`) in this model's sorted class probabilities (#1 = correct; lower is better).",
            )
            m4.metric(
                "Matching Errors",
                f"{len(filtered_errors):,} / {len(error_records):,}",
                help=f"Number of misclassifications of `{class_a}` as `{class_b}` matching the current Model/Dataset/Search filter.",
            )

    # Point-cloud dataset selector inside popout (defaults to the error's dataset!)
    default_dlg_cloud = (
        DATASET_CODE_TO_CLOUD_KEY.get(selected_err["dataset"], "unthresholded_probabilistic")
        if selected_err
        else st.session_state.get("ce_cloud_key", "thresholded")
    )
    dlg_cloud_state_key = f"dlg_cloud_{class_a}_{class_b}_{misclassified_sid}"
    if dlg_cloud_state_key not in st.session_state:
        st.session_state[dlg_cloud_state_key] = default_dlg_cloud

    st.caption("Point cloud shown in both 3D panels:")
    dcols = st.columns(len(CE_CLOUD_OPTIONS))
    for dcol, (ckey, clbl) in zip(dcols, CE_CLOUD_OPTIONS):
        dcol.button(
            clbl,
            key=f"{dlg_cloud_state_key}_btn_{ckey}",
            type="primary" if st.session_state[dlg_cloud_state_key] == ckey else "secondary",
            width="stretch",
            on_click=_set_dlg_cloud,
            args=(dlg_cloud_state_key, ckey),
        )
    cloud_key = st.session_state[dlg_cloud_state_key]

    use_cloud = cloud_key != "none" and misclassified_sid is not None
    chosen_cloud: CloudData | None = None
    shape_xyz = (60, 60, 60)
    if use_cloud and misclassified_sid is not None:
        p = catalog.resolve_path(misclassified_sid, cloud_key)
        if p is not None and p.exists():
            spec = CLOUD_SPEC_BY_KEY[cloud_key]
            chosen_cloud = get_cloud_cached(str(p), cloud_key, 0.0, 40000 if spec.is_raw else 0)
            shape_xyz = chosen_cloud.shape_xyz

    # Choose predicted-class 3D conformer: CCD ideal OR any real experimental example ranked by 3D shape similarity!
    compare_code_b = class_b
    pred_exemplar_sid: str | None = None
    if is_rare_b:
        st.info(
            "`rare` is a catch-all bucket of ~1,000 infrequent PDB ligands with no single canonical chemical structure. "
            "Pick any ligand code or real `rare` example below to compare in the right panel."
        )
        rare_sids = [sid for sid in preds.sample_ids if preds.true_classes.get(sid) == "rare"][:200]
        r_c1, r_c2 = st.columns(2)
        fallback = next((c for c in ("NAG", "ATP", "LMT", "CLR") if c in catalog.comp_ids and c != class_a), catalog.comp_ids[0])
        compare_code_b = r_c1.selectbox(
            "Comparison ligand code (CCD ideal)",
            catalog.comp_ids,
            index=catalog.comp_ids.index(fallback),
            key=f"dlg_rare_cmp_{class_a}",
        )
        if rare_sids:
            rare_pick = r_c2.selectbox(
                "Or pick a real `rare` example from test set",
                ["(Use ligand code on left)"] + rare_sids,
                index=0,
                key=f"dlg_rare_ex_{class_a}",
            )
            if rare_pick != "(Use ligand code on left)":
                pred_exemplar_sid = rare_pick
                compare_code_b = catalog.entries[rare_pick]["comp_id"]
    else:
        if chosen_cloud is not None and len(chosen_cloud.coords_xyz) >= 4:
            ranked_b = rank_class_exemplars_by_similarity(
                chosen_cloud.coords_xyz, class_b, exclude_sid=misclassified_sid, max_exemplars=120
            )
        else:
            ranked_b = []
        if ranked_b:
            b_label_map = {r["sample_id"]: r["label"] for r in ranked_b}
            b_exemplars = [r["sample_id"] for r in ranked_b]
        else:
            test_b = [sid for sid in preds.sample_ids if preds.true_classes.get(sid) == class_b]
            extra_b = [
                sid
                for sid in catalog.sample_ids
                if catalog.entries[sid]["comp_id"].upper() == class_b.upper() and sid not in set(test_b)
            ]
            b_exemplars = (test_b + extra_b)[:120]
            b_label_map = {sid: f"{sid} (real experimental PDB conformer)" for sid in b_exemplars}

        ex_options = ["__CCD_IDEAL__"] + b_exemplars
        ex_choice = st.selectbox(
            f"Predicted class (`{class_b}`) structure example ({len(b_exemplars):,} real instances ranked by 3D shape sim)",
            options=ex_options,
            index=0,
            format_func=lambda v: (
                f"RCSB CCD ideal 3D conformer ({class_b})"
                if v == "__CCD_IDEAL__"
                else b_label_map.get(v, v)
            ),
            key=f"dlg_pred_ex_{class_a}_{class_b}_{misclassified_sid}",
            help=f"Compare the misclassified cloud against either the canonical CCD ideal `{class_b}` geometry or any real experimental `{class_b}` conformer ranked by 3D PCA shape similarity.",
        )
        if ex_choice != "__CCD_IDEAL__":
            pred_exemplar_sid = ex_choice

    try:
        # Load right-panel structure (either selected real exemplar or CCD ideal)
        if pred_exemplar_sid is not None and pred_exemplar_sid in catalog.entries:
            eb = catalog.entries[pred_exemplar_sid]
            s_b = get_pdb_structure_cached(pred_exemplar_sid, eb["pdb_id"], eb["chain"], eb["resseq"], eb["comp_id"])
            pred_tag = f"Real exemplar {pred_exemplar_sid}"
        else:
            s_b = get_ccd_structure_cached(compare_code_b)
            pred_tag = "CCD ideal"

        if misclassified_sid is not None and misclassified_sid in catalog.entries:
            e = catalog.entries[misclassified_sid]
            ref_p = catalog.resolve_path(misclassified_sid, "no_threshold") or catalog.resolve_path(misclassified_sid, "thresholded")
            al_a = get_aligned_ligand(misclassified_sid, e["pdb_id"], e["chain"], e["resseq"], e["comp_id"], str(ref_p))
            heavy_a = np.array([c for a, c in zip(al_a.structure.atoms, al_a.coords_xyz) if a.element.upper() != "H"], dtype=np.float64)
            ref_ctr = heavy_a.mean(axis=0) if len(heavy_a) else (chosen_cloud.coords_xyz.mean(axis=0) if chosen_cloud is not None else np.zeros(3))
            if chosen_cloud is not None:
                al_b = orient_structure_to_cloud(s_b, chosen_cloud.coords_xyz, chosen_cloud.values, target_center_xyz=ref_ctr, auto_rotate=True)
                clouds_list: list[CloudData | None] = [chosen_cloud, chosen_cloud]
                sub_a = f"{misclassified_sid} · {chosen_cloud.label} ({chosen_cloud.displayed_count:,} pts)"
                sub_b = f"{pred_tag} · {al_b.heavy_in_density_frac*100:.0f}% atoms ≤1.2 Å of cloud"
            else:
                al_b = orient_structure_to_cloud(s_b, heavy_a.astype(np.float32), None, target_center_xyz=ref_ctr, auto_rotate=True)
                clouds_list = [None, None]
                sub_a = f"{misclassified_sid} · real experimental PDB conformer"
                sub_b = f"{pred_tag} · {al_b.structure.metadata.formula or compare_code_b}"
        else:
            s_a = get_ccd_structure_cached(class_a)
            al_a = orient_structure_to_cloud(s_a, np.empty((0, 3), np.float32), None, target_center_xyz=np.zeros(3), auto_rotate=False)
            al_b = orient_structure_to_cloud(s_b, np.empty((0, 3), np.float32), None, target_center_xyz=np.zeros(3), auto_rotate=False)
            clouds_list = [None, None]
            sub_a = f"CCD ideal · {al_a.structure.metadata.formula or class_a}"
            sub_b = f"{pred_tag} · {al_b.structure.metadata.formula or compare_code_b}"

        dlg_opts = dict(viewer_options)
        dlg_opts["layout"] = "strip"
        dlg_opts["presentation_mode"] = True
        dlg_html = build_viewer_html(
            aligned=al_a,
            clouds=clouds_list,
            shape_xyz=shape_xyz,
            options=dlg_opts,
            height=440,
            export_filename=f"class_{class_a}_vs_{compare_code_b}_{misclassified_sid or 'ideal'}",
            panel_molecules=[al_a, al_b],
            panel_titles=[f"True: {al_a.structure.comp_id} ({misclassified_sid or class_a})", f"Predicted: {compare_code_b}"],
            panel_subtitles=[sub_a, sub_b],
        )
        components.html(dlg_html, height=450)

        # Side-by-side 2D diagrams + physical size stats
        c_left, c_right = st.columns(2)
        for col, code, lbl in [
            (c_left, al_a.structure.comp_id, f"True: {al_a.structure.comp_id}"),
            (c_right, compare_code_b, f"Predicted: {compare_code_b}"),
        ]:
            svg = get_2d_svg_cached(code)
            with col:
                if svg:
                    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
                    st.markdown(
                        f'<div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:8px;text-align:center;">'
                        f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%;max-height:130px;" />'
                        f'<div style="font-size:11.5px;font-weight:600;color:#334155;margin-top:4px;">{html_lib.escape(lbl)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        s_sim, chamfer_a = compute_structure_overlap_metrics(al_a, al_b)
        sim_b_str = (
            f"{s_sim:.0f}% shape · {chamfer_a:.2f} Å Chamfer"
            if np.isfinite(chamfer_a)
            else f"{s_sim:.0f}% shape"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    _mol_stats_row("True ligand", al_a, sub_a, similarity_label="Reference (100%)"),
                    _mol_stats_row("Predicted", al_b, sub_b, similarity_label=sim_b_str),
                ]
            ),
            hide_index=True,
            width="stretch",
        )

        # All model predictions for this exact error sample
        if misclassified_sid is not None and misclassified_sid in preds.sample_id_set:
            with st.expander(f"All model predictions for `{misclassified_sid}` ({pred_objective})", expanded=True):
                s_df = preds.get_sample_rows(misclassified_sid, objective=pred_objective)
                if not s_df.empty:
                    s_df["Certainty"] = (s_df["Certainty"] * 100.0).map(lambda x: f"{x:.1f}%")
                    st.dataframe(
                        s_df[["Model", "Dataset", "Predicted", "Correct", "Certainty", "True Rank"]],
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "Model": st.column_config.TextColumn("Model", help="3D model architecture."),
                            "Dataset": st.column_config.TextColumn("Dataset", help="Input point-cloud dataset (TU, TP, UP)."),
                            "Predicted": st.column_config.TextColumn("Predicted", help="Top-1 predicted ligand class."),
                            "Correct": st.column_config.CheckboxColumn("Correct", help="Whether top-1 prediction matches true class."),
                            "Certainty": st.column_config.TextColumn("Certainty", help="Softmax probability for the #1 Predicted class."),
                            "True Rank": st.column_config.NumberColumn("True Rank", help="1-based rank of the True Class (#1 = correct).", format="#%d"),
                        },
                    )
    except Exception as exc:
        st.error(f"Could not compare `{class_a}` vs `{compare_code_b}`: {exc}")


def render_class_explorer() -> None:
    catalog = get_dataset_catalog()
    preds = get_predictions_catalog()

    if len(catalog) == 0:
        st.error("No `.npz` blob files found in configured dataset directories.")
        return

    # Apply any pending class jump triggered by dataframe cell click before sidebar selectbox renders
    pending_cls = st.session_state.pop("_ce_pending_class", None)
    if pending_cls:
        st.session_state["ce_selected_class"] = pending_cls

    with st.sidebar:
        st.markdown("### 🔬 Class Explorer")
        presentation_mode = st.toggle(
            "Presentation Mode",
            value=False,
            key="ce_pres_mode",
            help="Hides model accuracy and confusion tables for clean demos and slides.",
        )

        st.divider()
        st.markdown("#### 1. Select Ligand Class")
        browse_mode = st.radio(
            "Class list",
            [f"Evaluated Classes ({len(preds.available_classes)})", f"All PDB Codes ({len(catalog.comp_ids)})"],
            index=0,
            help="Evaluated Classes are the 91 target classes in checkpoint_predictions/. All PDB Codes covers every 3-letter ligand code in the 66,557 blobs.",
        )
        class_options = preds.available_classes if browse_mode.startswith("Evaluated") else catalog.comp_ids

        default_cls = next((c for c in ("ATP", "ADP", "NAI", "NAG") if c in class_options), class_options[0])
        if st.session_state.get("ce_selected_class") not in class_options:
            st.session_state["ce_selected_class"] = default_cls

        selected_class = st.selectbox(
            "Ligand class",
            class_options,
            key="ce_selected_class",
            help="Choose a ligand class to inspect its canonical 2D/3D structure, real cryo-EM instance gallery, and model confusion profile.",
        )

        pred_objective = "min_val_loss"

        st.divider()
        st.markdown("#### 2. Instance Gallery")
        _ensure_ce_cloud_state()
        gallery_cloud_key = st.selectbox(
            "Point cloud (synced with gallery)",
            options=CE_CLOUD_KEYS,
            format_func=lambda k: (
                CLOUD_SPEC_BY_KEY[k].label if k in CLOUD_SPEC_BY_KEY else "Chemical Structure Only"
            ),
            key="ce_cloud_sidebar",
            on_change=_sync_ce_cloud,
            args=("ce_cloud_sidebar",),
            help="Which point-cloud dataset to show around each real cryo-EM instance in the gallery.",
        )

        sort_options = (
            ["Hardest (lowest model accuracy)", "Easiest (highest model accuracy)", "Random sample"]
            if (selected_class in preds.available_classes and not presentation_mode)
            else ["Random sample", "Alphabetical"]
        )
        gallery_sort = st.selectbox(
            "Default instance ordering",
            sort_options,
            index=0,
            help="How the initial gallery instances are picked (you can also swap any ligand manually in the gallery section).",
        )
        n_instances = st.slider("Number of instances", 2, 5, 4, 1)
        kabsch_align = st.checkbox(
            "Kabsch-align instances to same orientation",
            value=True,
            help="Rigidly rotates each real cryo-EM instance (molecule + point cloud) onto the first instance so you can directly compare conformations and density noise at exact 1:1 Å scale.",
        )
        if "Random" in gallery_sort:
            if st.button("🎲 Reshuffle instances", width="stretch"):
                st.session_state["ce_rand_seed"] = random.randint(1, 100000)

        st.divider()
        st.markdown("#### 3. Visual Style")
        chem_rep_map = {"Ball & Stick": "ball_and_stick", "Sticks (Licorice)": "sticks", "Space-filling (VdW)": "vdw", "Wireframe": "wireframe"}
        chem_rep = chem_rep_map[st.selectbox("Representation", list(chem_rep_map.keys()), index=0, key="ce_rep")]
        carbon_map = {"Dark Slate": "slate", "PyMOL Green": "green", "Light Silver": "silver", "Cyan": "cyan"}
        carbon_color = carbon_map[st.selectbox("Carbon color", list(carbon_map.keys()), index=0, key="ce_carb")]
        cloud_mode_map = {"Points (Fast GPU)": "points", "Lit Spheres": "spheres", "Smoothed Isosurface": "isosurface"}
        cloud_mode = cloud_mode_map[st.radio("Cloud rendering", list(cloud_mode_map.keys()), index=0, key="ce_cmode")]
        cmap_map = {"Ice / Cyan": "ice", "Viridis": "viridis", "Plasma": "plasma", "Cividis": "cividis", "Inferno": "inferno", "Slate / Gray": "slate"}
        colormap = cmap_map[st.selectbox("Density colormap", list(cmap_map.keys()), index=0, key="ce_cmap")]
        cloud_opacity = st.slider("Cloud opacity", 0.05, 1.0, 0.65, 0.05, key="ce_op")
        alpha_boost = st.slider(
            "Alpha boost (+x to all points)",
            0.0,
            1.0,
            0.0,
            0.01,
            key="ce_alpha_boost",
            help="Adds +x directly to the alpha channel of every point (clamped to 1.0). Default 0.0 keeps faint noise subtle; try +0.02 to +0.15 to show the full extent of background noise.",
        )
        theme = "dark" if st.radio("Canvas background", ["Light", "Dark"], horizontal=True, index=0, key="ce_theme") == "Dark" else "light"

    viewer_options: dict[str, Any] = {
        "layout": "strip",
        "theme": theme,
        "chem_rep": chem_rep,
        "carbon_color": carbon_color,
        "show_molecule": True,
        "show_labels": False,
        "show_hydrogens": False,
        "show_box": False,
        "cloud_mode": cloud_mode,
        "colormap": colormap,
        "cloud_opacity": cloud_opacity,
        "density_alpha": True,
        "alpha_boost": alpha_boost,
        "point_size": 4.5,
        "sphere_radius": 0.14,
        "presentation_mode": True,
    }

    is_rare = selected_class.lower() == "rare"
    full_cls_summary = (
        preds.get_class_summary(selected_class, objective=pred_objective)
        if selected_class in preds.available_classes
        else None
    )
    if full_cls_summary and full_cls_summary["sample_ids"]:
        class_sids = full_cls_summary["sample_ids"]
    else:
        class_sids = [
            sid
            for sid in catalog.sample_ids
            if catalog.entries[sid]["comp_id"].upper() == selected_class.upper()
            or catalog.entries[sid]["mapped_class"] == selected_class
        ]

    # ------------------------------------------------------------------
    # Section 1: Canonical 2D + 3D Chemical Identity (no dataset buttons here)
    # ------------------------------------------------------------------
    if is_rare:
        st.markdown("### 🔬 Class `rare` — Catch-all Infrequent Ligands")
        rare_comp_counts = Counter(catalog.entries[sid]["comp_id"] for sid in class_sids if sid in catalog.entries)
        st.info(
            f"`rare` groups **{len(rare_comp_counts):,}** distinct infrequent PDB ligand codes "
            f"(**{len(class_sids):,}** instances in the evaluated test set). Because it is a catch-all bucket, "
            "it has no single canonical chemical structure — explore real `rare` instances and confusion patterns below."
        )
        top_rare = ", ".join(f"`{k}` ({v})" for k, v in rare_comp_counts.most_common(15))
        if top_rare:
            st.caption(f"Most frequent ligand codes inside `rare`: {top_rare}")
    else:
        ccd_aligned: AlignedLigand | None = None
        try:
            ccd_struct = get_ccd_structure_cached(selected_class)
            ccd_aligned = orient_structure_to_cloud(
                ccd_struct,
                np.empty((0, 3), dtype=np.float32),
                None,
                target_center_xyz=np.zeros(3, dtype=np.float64),
                auto_rotate=False,
            )
            title_name = ccd_struct.metadata.name
        except Exception as exc:
            title_name = selected_class
            st.warning(f"Could not fetch CCD ideal 3D structure for `{selected_class}`: {exc}")

        st.markdown(f"### 🔬 Class `{selected_class}` — {title_name}")
        c_info, c_3d = st.columns([1.15, 1.85])
        with c_info:
            svg = get_2d_svg_cached(selected_class)
            if svg:
                b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
                st.markdown(
                    f'<div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;text-align:center;margin-bottom:10px;">'
                    f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%;max-height:190px;" />'
                    f'<div style="font-size:11px;color:#64748b;margin-top:4px;">2D Chemical Diagram ({html_lib.escape(selected_class)})</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            lines = []
            if ccd_aligned is not None:
                m = ccd_aligned.structure.metadata
                heavy_n = sum(1 for a in ccd_aligned.structure.atoms if a.element.upper() != "H")
                if m.formula:
                    lines.append(_hover_stat_line("Formula", f"<code>{html_lib.escape(m.formula)}</code>", "Chemical element composition of this ligand class."))
                if m.formula_weight:
                    lines.append(_hover_stat_line("Molecular weight", f"{m.formula_weight:.2f} Da", "Mass of one molecule in Daltons (Da = g/mol)."))
                lines.append(_hover_stat_line("Atoms & bonds", f"{heavy_n} heavy atoms, {len(ccd_aligned.structure.bonds)} bonds", "Count of non-hydrogen atoms and covalent bonds in the canonical CCD molecule."))
            all_ds_cnt = sum(1 for sid in catalog.sample_ids if catalog.entries[sid]["comp_id"].upper() == selected_class.upper())
            test_cnt = len(full_cls_summary["sample_ids"]) if full_cls_summary else 0
            lines.append(_hover_stat_line("Dataset count", f"{all_ds_cnt:,} total blobs · {test_cnt:,} in evaluated test set", "Total occurrences of this ligand across all 66,557 blobs and in the 13,172-ligand held-out test set."))
            st.markdown("".join(lines), unsafe_allow_html=True)
            if ccd_aligned is not None:
                st.markdown(_element_legend_html(ccd_aligned, carbon_color, False), unsafe_allow_html=True)

        with c_3d:
            if ccd_aligned is not None:
                canon_html = build_viewer_html(
                    aligned=ccd_aligned,
                    clouds=[None],
                    shape_xyz=(40, 40, 40),
                    options=viewer_options,
                    height=370,
                    export_filename=f"class_{selected_class}_canonical_3d",
                    panel_titles=[f"Canonical 3D Structure: {selected_class}"],
                    panel_subtitles=["RCSB CCD ideal conformer · hover any atom for element & weight"],
                )
                components.html(canon_html, height=380)

    # ------------------------------------------------------------------
    # Section 2: Synchronized Multi-Instance 3D Gallery (with inline dataset + ligand picker)
    # ------------------------------------------------------------------
    st.divider()
    st.markdown(f"#### 🧩 Real Cryo-EM Instances of `{selected_class}` (Synchronized 1:1 Ångström Scale)")
    gallery_cloud_key = _dataset_switcher_bar("ce_cloud_sec2", label="Switch point-cloud dataset for gallery (synced with sidebar)")

    if not class_sids:
        st.info(f"No `.npz` instances found for `{selected_class}`.")
    else:
        ordered_sids = list(class_sids)
        if "Hardest" in gallery_sort and full_cls_summary:
            ordered_sids.sort(key=lambda sid: (full_cls_summary["sample_accuracy"].get(sid, 1.0), sid))
        elif "Easiest" in gallery_sort and full_cls_summary:
            ordered_sids.sort(key=lambda sid: (-full_cls_summary["sample_accuracy"].get(sid, 0.0), sid))
        elif "Random" in gallery_sort:
            rng = random.Random(st.session_state.get("ce_rand_seed", 42))
            rng.shuffle(ordered_sids)

        auto_picked = ordered_sids[: min(n_instances, len(ordered_sids))]
        picker_key = f"ce_pick_{selected_class}_{gallery_sort}_{n_instances}_{st.session_state.get('ce_rand_seed', 42)}"
        picked_sids = st.multiselect(
            f"Displayed ligands (pick or swap up to 5 from {len(ordered_sids):,} instances)",
            options=ordered_sids,
            default=auto_picked,
            max_selections=5,
            key=picker_key,
            format_func=lambda sid: (
                f"{sid} ({full_cls_summary['sample_accuracy'][sid]*100:.0f}% ✓)"
                if (full_cls_summary and not presentation_mode and sid in full_cls_summary["sample_accuracy"])
                else sid
            ),
            help="Remove or add any real ligand instance of this class to compare them side-by-side in the synchronized 3D gallery.",
        )

        if not picked_sids:
            st.info("Select at least one ligand above to render the 3D gallery.")
        else:
            gal_mols: list[AlignedLigand | None] = []
            gal_clouds: list[CloudData | None] = []
            gal_titles: list[str | None] = []
            gal_subs: list[str | None] = []
            ref_al: AlignedLigand | None = None
            max_shape = [40, 40, 40]

            with st.spinner(f"Loading & aligning {len(picked_sids)} real instances of {selected_class}..."):
                for sid in picked_sids:
                    e = catalog.entries.get(sid)
                    if not e:
                        continue
                    ref_p = catalog.resolve_path(sid, "no_threshold") or catalog.resolve_path(sid, "thresholded")
                    if ref_p is None:
                        continue
                    try:
                        al = get_aligned_ligand(sid, e["pdb_id"], e["chain"], e["resseq"], e["comp_id"], str(ref_p))
                    except Exception:
                        continue

                    c_obj: CloudData | None = None
                    if gallery_cloud_key != "none":
                        cp = catalog.resolve_path(sid, gallery_cloud_key)
                        if cp is not None and cp.exists():
                            spec = CLOUD_SPEC_BY_KEY[gallery_cloud_key]
                            c_obj = get_cloud_cached(str(cp), gallery_cloud_key, 0.0, 25000 if spec.is_raw else 0)
                            max_shape = [max(max_shape[i], c_obj.shape_xyz[i]) for i in range(3)]

                    if ref_al is None:
                        ref_al = al
                    elif kabsch_align and not is_rare:
                        co = compute_rigid_co_orientation(al, ref_al, is_chain_swap=True)
                        al = apply_rigid_transform_to_ligand(al, co)
                        if c_obj is not None:
                            c_obj = apply_rigid_transform_to_cloud(c_obj, co)
                    else:
                        co = compute_rigid_co_orientation(al, ref_al, is_chain_swap=False)
                        al = apply_rigid_transform_to_ligand(al, co)
                        if c_obj is not None:
                            c_obj = apply_rigid_transform_to_cloud(c_obj, co)

                    acc_pct = (
                        f" · {full_cls_summary['sample_accuracy'][sid]*100:.0f}% models ✓"
                        if (full_cls_summary and not presentation_mode and sid in full_cls_summary["sample_accuracy"])
                        else ""
                    )
                    gal_mols.append(al)
                    gal_clouds.append(c_obj)
                    gal_titles.append(sid)
                    pts_txt = f"{c_obj.displayed_count:,} pts" if c_obj is not None else "molecule only"
                    gal_subs.append(f"{e['comp_id']} · {pts_txt}{acc_pct}")

            if gal_mols:
                gal_opts = dict(viewer_options)
                gal_opts["layout"] = "strip" if len(gal_mols) <= 3 else "grid"
                gal_html = build_viewer_html(
                    aligned=ref_al,
                    clouds=gal_clouds,
                    shape_xyz=tuple(max_shape),
                    options=gal_opts,
                    height=520 if len(gal_mols) >= 4 else 420,
                    export_filename=f"class_{selected_class}_gallery_{len(gal_mols)}",
                    panel_molecules=gal_mols,
                    panel_titles=gal_titles,
                    panel_subtitles=gal_subs,
                )
                components.html(gal_html, height=530 if len(gal_mols) >= 4 else 430)

                jump_cols = st.columns(len(gal_titles))
                for col, sid in zip(jump_cols, gal_titles):
                    if sid and col.button(f"Open `{sid}` in 5-Cloud Viewer", key=f"jump_{sid}", width="stretch"):
                        st.session_state["selected_sample_id"] = sid
                        st.switch_page(str(Path(__file__).resolve().parent / "ligand_cloud_viewer.py"))

    # ------------------------------------------------------------------
    # Section 3: Class Performance & Per-Error-Class Explorer (Hideable in Presentation Mode)
    # ------------------------------------------------------------------
    if not presentation_mode and full_cls_summary is not None:
        st.divider()
        st.markdown(f"#### 📊 Class `{selected_class}` Performance & Confusions (`{pred_objective}`)")

        # Single-row dataset filter wired directly to BOTH tables (All button + TU / TP / UP checkboxes)
        for d in ("TU", "TP", "UP"):
            st.session_state.setdefault(f"ce_ds_{d}", True)
        all_checked = all(st.session_state[f"ce_ds_{d}"] for d in ("TU", "TP", "UP"))

        fc0, fc1, fc2, fc3, fc4 = st.columns([0.75, 0.65, 0.65, 0.65, 3.3])
        fc0.button(
            "All",
            key="ce_ds_all_btn",
            type="primary" if all_checked else "secondary",
            width="stretch",
            on_click=_select_all_perf_datasets,
            help="Show combined statistics across all three evaluated datasets (TU, TP, and UP).",
        )
        fc1.checkbox("TU", key="ce_ds_TU", help="Include Thresholded Uniform (TU) model runs in both tables.")
        fc2.checkbox("TP", key="ce_ds_TP", help="Include Thresholded Probabilistic (TP) model runs in both tables.")
        fc3.checkbox("UP", key="ce_ds_UP", help="Include Unthresholded Probabilistic (UP) model runs in both tables.")

        active_ds = [d for d in ("TU", "TP", "UP") if st.session_state[f"ce_ds_{d}"]]
        fc4.caption(
            f"Showing statistics for: **{', '.join(active_ds)}**"
            if active_ds
            else "Select at least one dataset (TU, TP, UP) or click **All**."
        )

        if not active_ds:
            st.info("Check at least one dataset (`TU`, `TP`, `UP`) or click **All** to view performance and confusion statistics.")
            return

        try:
            filtered_summary = preds.get_class_summary(
                selected_class, objective=pred_objective, datasets=active_ds
            )
        except TypeError:
            # Handle stale @st.cache_resource PredictionsCatalog across hot reloads
            st.cache_resource.clear()
            preds = load_predictions_catalog()
            filtered_summary = preds.get_class_summary(
                selected_class, objective=pred_objective, datasets=active_ds
            )

        col_perf, col_conf = st.columns([1.25, 1.25])

        with col_perf:
            st.caption("Accuracy and true-class rank across the selected dataset runs on the held-out test set.")
            perf_df = filtered_summary["per_run_df"]
            if not perf_df.empty:
                st.dataframe(
                    perf_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Model": st.column_config.TextColumn("Model", help="3D neural network architecture name."),
                        "Dataset": st.column_config.TextColumn("Dataset", help="Input point-cloud dataset: TU, TP, or UP."),
                        "Accuracy (%)": st.column_config.NumberColumn("Accuracy (%)", help="Percentage of test instances of this class predicted correctly (class recall).", format="%.1f%%"),
                        "Correct / Total": st.column_config.TextColumn("Correct / Total", help="Correctly classified instances out of total test instances of this class."),
                        "Mean True Rank": st.column_config.NumberColumn("Mean True Rank", help="Average 1-based rank of this true class across test instances (1.00 = perfect; lower is better).", format="%.2f"),
                        "Mean Certainty (%)": st.column_config.NumberColumn("Mean Certainty (%)", help="Average model softmax probability for its #1 predicted class on instances of this class.", format="%.1f%%"),
                    },
                )

        with col_conf:
            conf_df = filtered_summary["top_confusions_df"]
            st.caption(
                f"Errors across **{', '.join(active_ds)}** "
                f"({filtered_summary['total_errors']:,} total errors across {len(conf_df)} classes). "
                "Click **Compare** to open the error-example popout, or **Show class** to open that class."
            )
            if conf_df.empty:
                st.success(f"Zero errors on `{selected_class}` for {', '.join(active_ds)} ({pred_objective})!")
            else:
                errors_by_pred = filtered_summary["errors_by_predicted"]
                display_conf = conf_df.copy()
                display_conf["Compare"] = "Compare ↗"
                display_conf["Show class"] = "Show class →"

                def _link_style(_val: Any) -> str:
                    return "color: #2563eb; text-decoration: underline; font-weight: 500;"

                conf_key = f"ce_conf_df_{selected_class}_{pred_objective}_{'_'.join(active_ds)}"
                event = st.dataframe(
                    display_conf.style.map(_link_style, subset=["Compare", "Show class"]),
                    hide_index=True,
                    width="stretch",
                    key=conf_key,
                    on_select="rerun",
                    selection_mode="single-cell",
                    column_config={
                        "Confused As": st.column_config.TextColumn(
                            "Confused As",
                            help="Wrong ligand class predicted instead of the true class.",
                        ),
                        "Error Count": st.column_config.NumberColumn(
                            "Error Count",
                            help="Number of model × dataset predictions that made this specific confusion.",
                        ),
                        "Share of Errors (%)": st.column_config.NumberColumn(
                            "Share of Errors (%)",
                            help="Percentage of all errors on this class attributed to this confusion.",
                            format="%.1f%%",
                        ),
                        "Compare": st.column_config.TextColumn(
                            "Compare",
                            help="Click this cell to open the synchronized 3D comparison popout with all error examples and rank/probability stats.",
                        ),
                        "Show class": st.column_config.TextColumn(
                            "Show class",
                            help="Click this cell to jump straight to this confused class in Class Explorer.",
                        ),
                    },
                )

                cells = event.selection.get("cells", []) if event and event.selection else []
                selected_err_cls: str | None = None
                triggered_compare: str | None = None
                if cells:
                    row_idx, col_name = cells[0]
                    if 0 <= row_idx < len(display_conf):
                        selected_err_cls = str(display_conf.iloc[row_idx]["Confused As"])
                        cell_sig = (conf_key, row_idx, col_name)
                        if st.session_state.get("_ce_last_conf_cell") != cell_sig:
                            st.session_state["_ce_last_conf_cell"] = cell_sig
                            if col_name == "Show class":
                                st.session_state["_ce_pending_class"] = selected_err_cls
                                st.rerun()
                            else:
                                triggered_compare = selected_err_cls
                else:
                    st.session_state["_ce_last_conf_cell"] = None

                if selected_err_cls is not None:
                    ac1, ac2 = st.columns(2)
                    if ac1.button(
                        f"🔍 Compare `{selected_class}` vs `{selected_err_cls}`",
                        key=f"reopen_cmp_{conf_key}_{selected_err_cls}",
                        width="stretch",
                    ):
                        triggered_compare = selected_err_cls
                    ac2.button(
                        f"🔬 Show class `{selected_err_cls}`",
                        key=f"reopen_show_{conf_key}_{selected_err_cls}",
                        width="stretch",
                        on_click=_jump_to_class,
                        args=(selected_err_cls,),
                    )

                if triggered_compare is not None:
                    open_class_confusion_dialog(
                        class_a=selected_class,
                        class_b=triggered_compare,
                        error_records=errors_by_pred.get(triggered_compare, []),
                        viewer_options=viewer_options,
                        catalog=catalog,
                        preds=preds,
                        pred_objective=pred_objective,
                    )


render_class_explorer()
