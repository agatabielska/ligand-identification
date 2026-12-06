"""Interactive 3D Ligand Chemical Structure & 5-Point-Cloud Synchronized Viewer.

Can be launched via the multi-page entry point:
    uv run streamlit run src/visualizations/app.py
or standalone:
    uv run streamlit run src/visualizations/ligand_cloud_viewer.py
"""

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
    RigidCoOrientation,
    align_ligand_to_density,
    apply_rigid_transform_to_cloud,
    fetch_ccd_ideal_structure,
    fetch_ligand_2d_svg,
    fetch_ligand_structure,
    get_element_info,
    orient_structure_to_cloud,
    resolve_mismatched_cloud_alignment,
)
from src.visualizations.data_index import (
    CLOUD_SPEC_BY_KEY,
    CLOUD_SPECS,
    VOXEL_SIZE_ANGSTROM,
    CloudData,
    DatasetCatalog,
    build_or_load_catalog,
    load_cloud,
    load_dense_zyx,
)
from src.visualizations.desktop_export import build_desktop_bundle_zip
from src.visualizations.predictions_index import (
    PredictionsCatalog,
    load_predictions_catalog,
)
from src.visualizations.viewer_builder import build_viewer_html

try:
    st.set_page_config(
        layout="wide",
        page_title="Ligand & 5-Cloud Viewer",
        page_icon="🧬",
    )
except st.errors.StreamlitAPIException:
    pass


# ---------------------------------------------------------------------------
# Cached resource & data loaders
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Indexing 5 point-cloud datasets...")
def get_dataset_catalog() -> DatasetCatalog:
    return build_or_load_catalog()


@st.cache_resource(show_spinner="Loading model prediction CSVs...")
def get_predictions_catalog() -> PredictionsCatalog:
    return load_predictions_catalog()


@st.cache_data(max_entries=128, show_spinner=False)
def get_aligned_ligand(
    sample_id: str,
    pdb_id: str,
    chain: str,
    resseq: str,
    comp_id: str,
    ref_density_path: str,
) -> AlignedLigand:
    struct = fetch_ligand_structure(sample_id, pdb_id, chain, resseq, comp_id)
    dense_zyx = load_dense_zyx(Path(ref_density_path))
    return align_ligand_to_density(struct, dense_zyx)


@st.cache_data(max_entries=128, show_spinner=False)
def get_mismatched_co_orientation(
    sample_id: str,
    pdb_id: str,
    chain: str,
    resseq: str,
    comp_id: str,
    ref_density_path: str,
    alt_density_path: str,
) -> RigidCoOrientation:
    ref_aligned = get_aligned_ligand(sample_id, pdb_id, chain, resseq, comp_id, ref_density_path)
    alt_dense_zyx = load_dense_zyx(Path(alt_density_path))
    _, transform = resolve_mismatched_cloud_alignment(ref_aligned, alt_dense_zyx)
    return transform


@st.cache_data(max_entries=256, show_spinner=False)
def get_cloud_cached(
    path_str: str,
    cloud_key: str,
    floor_frac: float,
    max_points: int,
) -> CloudData:
    return load_cloud(
        Path(path_str),
        cloud_key=cloud_key,
        floor_frac=floor_frac,
        max_points=max_points,
    )


@st.cache_data(max_entries=256, show_spinner=False)
def get_2d_svg_cached(comp_id: str) -> str | None:
    return fetch_ligand_2d_svg(comp_id)


@st.cache_data(max_entries=128, show_spinner=False)
def get_ccd_structure_cached(comp_id: str):
    return fetch_ccd_ideal_structure(comp_id)


@st.cache_data(max_entries=128, show_spinner=False)
def get_pdb_structure_cached(sample_id: str, pdb_id: str, chain: str, resseq: str, comp_id: str):
    return fetch_ligand_structure(sample_id, pdb_id, chain, resseq, comp_id)


DATASET_CODE_TO_CLOUD_KEY = {
    "TU": "thresholded_uniform",
    "TP": "thresholded_probabilistic",
    "UP": "unthresholded_probabilistic",
}


def _mol_stats_row(role: str, aligned: AlignedLigand, cloud_fit_label: str) -> dict[str, Any]:
    s = aligned.structure
    m = s.metadata
    heavy = [c for a, c in zip(s.atoms, aligned.coords_xyz) if a.element.upper() != "H"]
    span = float(max(np.ptp(np.array(heavy), axis=0))) if len(heavy) > 1 else 0.0
    return {
        "Role": role,
        "Code": s.comp_id,
        "Name": m.name,
        "Formula": m.formula or "—",
        "Weight (Da)": f"{m.formula_weight:.1f}" if m.formula_weight else "—",
        "Heavy Atoms": len(heavy),
        "Max Span (Å)": f"{span:.1f} Å",
        "Cloud Fit": cloud_fit_label,
    }


@st.dialog("True Ligand vs. Predicted Class — Synchronized 3D Comparison", width="large")
def open_prediction_comparison_dialog(
    sample_id: str,
    true_aligned: AlignedLigand,
    model_name: str,
    dataset_code: str,
    true_class: str,
    predicted_class: str,
    certainty: float,
    true_rank: int,
    loaded_clouds: dict[str, CloudData],
    shape_xyz: tuple[int, int, int],
    base_viewer_options: dict[str, Any],
    catalog: DatasetCatalog,
    extra_predicted_classes: list[str] | None = None,
) -> None:
    """Popout modal comparing the true ligand and predicted class(es) at exact 1:1 Å scale inside the same point cloud."""
    status_str = "✓ Correct" if predicted_class == true_class else "✗ Misclassified"
    st.markdown(
        f"**{model_name}** on **{dataset_code}** — {status_str} · "
        f"Predicted **`{predicted_class}`** (`{certainty*100:.1f}%` certainty for `{predicted_class}`) · "
        f"True class **`{true_class}`** ranked **#{true_rank}**"
    )
    st.caption(
        "All panels share the **exact same point cloud**, **1:1 physical Ångström scale**, and **synchronized camera** "
        "(rotate/zoom/pan any panel). Hover any atom for its element name and atomic weight."
    )

    # Controls row inside popout
    c1, c2, c3 = st.columns([1.2, 1.4, 1.4])
    default_cloud_key = DATASET_CODE_TO_CLOUD_KEY.get(dataset_code, "thresholded_uniform")
    avail_cloud_keys = [spec.key for spec in CLOUD_SPECS if spec.key in loaded_clouds]
    cloud_labels = {spec.key: spec.label for spec in CLOUD_SPECS}
    def_idx = avail_cloud_keys.index(default_cloud_key) if default_cloud_key in avail_cloud_keys else 0
    chosen_cloud_key = c1.selectbox(
        "Point cloud shown in all panels",
        avail_cloud_keys,
        index=def_idx,
        format_func=lambda k: cloud_labels[k],
        key="dlg_cloud_key",
        help="Defaults to the exact dataset cloud the model evaluated; switch to inspect NoThreshold/Thresholded/TU/TP/UP too.",
    )
    chosen_cloud = loaded_clouds[chosen_cloud_key]

    source_mode = c2.radio(
        "Predicted class 3D geometry",
        ["RCSB CCD ideal (auto-oriented)", "Real dataset exemplar (auto-oriented)", "CCD ideal (no auto-rotation)"],
        index=0,
        key="dlg_geom_mode",
        help="Choose how the predicted class's 3D structure is sourced and oriented inside the point cloud (always at exact 1:1 Ångström scale).",
    )

    # Determine comparison target codes (handle 'rare' gracefully)
    all_comp_codes = catalog.comp_ids
    is_rare_pred = predicted_class.lower() == "rare"
    if is_rare_pred:
        st.info(
            "`rare` is a catch-all bucket of ~1,000 infrequent PDB ligands with no single canonical chemical structure. "
            "Pick any ligand code below to compare against this point cloud."
        )
        fallback_code = next((c for c in ("NAG", "ATP", "LMT", "CLR") if c in all_comp_codes and c != true_aligned.structure.comp_id), all_comp_codes[0])
        primary_code = c3.selectbox(
            "Compare against ligand code",
            all_comp_codes,
            index=all_comp_codes.index(fallback_code),
            key="dlg_rare_pick",
        )
        compare_codes = [primary_code]
    else:
        default_extras = [c for c in (extra_predicted_classes or []) if c != predicted_class and c != true_aligned.structure.comp_id and c.lower() != "rare"]
        extra_picks = c3.multiselect(
            "Add extra classes to compare (up to 3)",
            [c for c in all_comp_codes if c != predicted_class and c != true_aligned.structure.comp_id],
            default=default_extras[:2],
            max_selections=3,
            key="dlg_extra_codes",
            help="Optionally view up to 5 structures side-by-side inside the exact same point cloud with synced zoom & rotation.",
        )
        compare_codes = [predicted_class] + extra_picks

    # Reference center = heavy-atom centroid of true aligned ligand
    true_heavy = np.array(
        [c for a, c in zip(true_aligned.structure.atoms, true_aligned.coords_xyz) if a.element.upper() != "H"],
        dtype=np.float64,
    )
    ref_center = true_heavy.mean(axis=0) if len(true_heavy) else chosen_cloud.coords_xyz.mean(axis=0)

    # Build aligned panel structures
    panel_mols: list[AlignedLigand | None] = [true_aligned]
    panel_clouds: list[CloudData | None] = [chosen_cloud]
    panel_titles: list[str | None] = [f"True: {true_aligned.structure.comp_id} ({sample_id})"]
    w_true = f"{true_aligned.structure.metadata.formula_weight:.0f} Da · " if true_aligned.structure.metadata.formula_weight else ""
    panel_subtitles: list[str | None] = [f"{w_true}{chosen_cloud.label} ({chosen_cloud.displayed_count:,} pts)"]
    stats_rows = [_mol_stats_row("True ligand", true_aligned, f"{true_aligned.heavy_in_density_frac*100:.0f}% in raw density")]
    svg_items: list[tuple[str, str]] = [(f"True: {true_aligned.structure.comp_id}", true_aligned.structure.comp_id)]

    auto_rot = "no auto-rotation" not in source_mode
    use_exemplar = "exemplar" in source_mode

    for idx_c, code in enumerate(compare_codes):
        role_lbl = "Predicted" if (idx_c == 0 and not is_rare_pred) else "Compare"
        try:
            struct_obj = None
            src_tag = "CCD ideal"
            if use_exemplar:
                ex_id = next((sid for sid in catalog.sample_ids if catalog.entries[sid]["comp_id"].upper() == code.upper()), None)
                if ex_id:
                    ex_e = catalog.entries[ex_id]
                    struct_obj = get_pdb_structure_cached(ex_id, ex_e["pdb_id"], ex_e["chain"], ex_e["resseq"], ex_e["comp_id"])
                    src_tag = f"Exemplar {ex_id}"
            if struct_obj is None:
                struct_obj = get_ccd_structure_cached(code)
            al_pred = orient_structure_to_cloud(
                struct_obj,
                chosen_cloud.coords_xyz,
                chosen_cloud.values,
                target_center_xyz=ref_center,
                auto_rotate=auto_rot,
            )
            panel_mols.append(al_pred)
            panel_clouds.append(chosen_cloud)
            panel_titles.append(f"{role_lbl}: {code} ({src_tag})")
            w_p = f"{al_pred.structure.metadata.formula_weight:.0f} Da · " if al_pred.structure.metadata.formula_weight else ""
            panel_subtitles.append(f"{w_p}{al_pred.heavy_in_density_frac*100:.0f}% atoms ≤1.2 Å of cloud")
            stats_rows.append(_mol_stats_row(role_lbl, al_pred, f"{al_pred.heavy_in_density_frac*100:.0f}% ≤1.2 Å"))
            svg_items.append((f"{role_lbl}: {code}", code))
        except Exception as exc:
            st.warning(f"Could not load 3D structure for `{code}`: {exc}")

    dlg_opts = dict(base_viewer_options)
    dlg_opts["layout"] = "strip" if len(panel_mols) <= 3 else "grid"
    dlg_opts["presentation_mode"] = True  # Keep popout tile headers clean

    dlg_html = build_viewer_html(
        aligned=true_aligned,
        clouds=panel_clouds,
        shape_xyz=shape_xyz,
        options=dlg_opts,
        height=470,
        export_filename=f"{sample_id}_vs_{'_'.join(compare_codes)}_{chosen_cloud_key}",
        panel_molecules=panel_mols,
        panel_titles=panel_titles,
        panel_subtitles=panel_subtitles,
    )
    components.html(dlg_html, height=480)

    # Side-by-side 2D chemical diagrams & molecular size comparison table
    svg_cols = st.columns(len(svg_items))
    for col, (lbl, code) in zip(svg_cols, svg_items):
        svg = get_2d_svg_cached(code)
        with col:
            if svg:
                b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
                st.markdown(
                    f'<div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:8px;text-align:center;">'
                    f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%;max-height:140px;" />'
                    f'<div style="font-size:11.5px;color:#334155;font-weight:600;margin-top:4px;">{html_lib.escape(lbl)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption(f"2D diagram unavailable for `{code}`.")

    st.dataframe(
        pd.DataFrame(stats_rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Role": st.column_config.TextColumn("Role", help="Whether this row is the ground-truth ligand or a predicted/comparison class."),
            "Code": st.column_config.TextColumn("Code", help="3-letter RCSB PDB Chemical Component Dictionary code."),
            "Name": st.column_config.TextColumn("Name", help="Official chemical name of the compound."),
            "Formula": st.column_config.TextColumn("Formula", help="Element composition of the molecule."),
            "Weight (Da)": st.column_config.TextColumn("Weight (Da)", help="Molecular weight in Daltons (g/mol). Large differences highlight size mismatches."),
            "Heavy Atoms": st.column_config.NumberColumn("Heavy Atoms", help="Number of non-hydrogen atoms in the chemical structure."),
            "Max Span (Å)": st.column_config.TextColumn("Max Span (Å)", help="Longest bounding-box dimension of the heavy atoms in Ångströms (1 Å = 0.1 nm)."),
            "Cloud Fit": st.column_config.TextColumn("Cloud Fit", help="Fraction of heavy atoms within 1.2 Å of the displayed point cloud (higher = better geometric fit)."),
        },
    )


CARBON_HEX = {
    "slate": "#374151",
    "green": "#22c55e",
    "silver": "#cbd5e1",
    "cyan": "#06b6d4",
}

CPK_HEX = {
    "N": "#2563eb",
    "O": "#ef4444",
    "S": "#eab308",
    "P": "#f97316",
    "F": "#84cc16",
    "CL": "#16a34a",
    "BR": "#991b1b",
    "I": "#7e22ce",
    "H": "#f8fafc",
    "B": "#f472b6",
    "SI": "#d97706",
    "SE": "#ea580c",
    "MG": "#10b981",
    "CA": "#22c55e",
    "ZN": "#6366f1",
    "FE": "#c2410c",
    "MN": "#a855f7",
    "CU": "#b45309",
    "NI": "#14b8a6",
    "CO": "#ec4899",
    "NA": "#8b5cf6",
    "K": "#7c3aed",
}


def _hover_span(inner_html: str, tooltip: str) -> str:
    safe_tip = html_lib.escape(tooltip, quote=True)
    return (
        f'<span title="{safe_tip}" '
        f'style="cursor:help;border-bottom:1px dotted rgba(100,116,139,0.65);padding-bottom:1px;">'
        f"{inner_html}</span>"
    )


def _hover_stat_line(label: str, value_html: str, tooltip: str) -> str:
    return f'<div style="margin:3px 0;font-size:0.92rem;">{_hover_span(f"<b>{html_lib.escape(label)}:</b>", tooltip)} {value_html}</div>'


def _element_legend_html(aligned: AlignedLigand, carbon_color: str, show_hydrogens: bool) -> str:
    counts = Counter(
        a.element.upper() for a in aligned.structure.atoms if (a.element.upper() != "H" or show_hydrogens)
    )
    if not counts:
        return ""
    chips = []
    for sym, cnt in counts.most_common():
        name, z_num, weight = get_element_info(sym)
        col = CARBON_HEX.get(carbon_color, "#374151") if sym == "C" else CPK_HEX.get(sym, "#94a3b8")
        w_str = f"{weight} Da" if weight is not None else "n/a"
        z_str = f"atomic #{z_num}" if z_num is not None else ""
        tip = f"{name} ({sym}): {cnt} atom(s) in this ligand · Atomic weight: {w_str} (g/mol){' · ' + z_str if z_str else ''}"
        safe_tip = html_lib.escape(tip, quote=True)
        chips.append(
            f'<span title="{safe_tip}" style="display:inline-flex;align-items:center;gap:5px;'
            f'cursor:help;padding:2px 8px;border-radius:999px;font-size:11.5px;'
            f'background:rgba(148,163,184,0.14);border:1px solid rgba(148,163,184,0.32);">'
            f'<span style="width:9px;height:9px;border-radius:50%;background:{col};'
            f'border:1px solid rgba(0,0,0,0.25);display:inline-block;"></span>'
            f"<b>{html_lib.escape(name)}</b> ({html_lib.escape(sym)}) ×{cnt} · {w_str}</span>"
        )
    return (
        '<div style="margin-top:8px;">'
        f'<div style="font-size:11.5px;color:#64748b;margin-bottom:4px;">'
        f'{_hover_span("Elements in this molecule (hover any atom in 3D or chip below)", "Color key for the 3D chemical structure. Atomic weight is given in Daltons (Da = g/mol).")}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{"".join(chips)}</div>'
        "</div>"
    )


def _style_pred_cell(val: Any) -> str:
    s = str(val)
    if s.startswith("✓"):
        return "background-color: rgba(34, 197, 94, 0.16); color: #15803d; font-weight: 600;"
    if s.startswith("✗"):
        return "background-color: rgba(239, 68, 68, 0.14); color: #b91c1c; font-weight: 600;"
    return "color: #94a3b8;"


# ---------------------------------------------------------------------------
# Main Page
# ---------------------------------------------------------------------------

def render_page() -> None:
    catalog = get_dataset_catalog()
    preds = get_predictions_catalog()

    if len(catalog) == 0:
        st.error(
            "No `.npz` blob files were found in the configured dataset directories. "
            "Check the paths in the sidebar or set `LIGAND_VIZ_*_DIR` environment variables."
        )
        return

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🧬 Ligand & 5-Cloud Viewer")
        presentation_mode = st.toggle(
            "Presentation Mode",
            value=False,
            help="Hides model prediction tables, CSV filters, and tile badges for clean demos and figures.",
        )

        st.divider()
        st.markdown("#### 1. Search & Filter Ligand")

        has_preds = len(preds.sample_ids) > 0
        scope_options = (
            [f"Evaluated Test Set ({len(preds.sample_ids):,})", f"All Ligands ({len(catalog):,})"]
            if has_preds
            else [f"All Ligands ({len(catalog):,})"]
        )
        scope = st.radio(
            "Dataset scope",
            scope_options,
            index=0,
            help="Evaluated Test Set focuses on the 13,172 held-out ligands with model predictions in checkpoint_predictions/. All Ligands browses all 66,557 blobs.",
        )
        in_test_scope = has_preds and scope.startswith("Evaluated Test Set")

        search_q = st.text_input(
            "Search filename / PDB / ligand",
            placeholder="e.g. 7R46, ATP, 3JD4_D_603_NAI",
            help="Matches any part of the ligand filename (<PDB>_<Chain>_<Res>_<Code>) or its mapped class name.",
        ).strip()

        # Model/Dataset disagreement filters (Test Set only, hidden in Presentation Mode)
        pred_objective = "val_acc"
        pred_allowed: set[str] | None = None
        if in_test_scope:
            pred_allowed = set(preds.sample_ids)
            if not presentation_mode:
                with st.expander("Model & Dataset Comparison Filter", expanded=True):
                    pred_objective = st.radio(
                        "Checkpoint objective",
                        preds.available_objectives,
                        horizontal=True,
                        key="pred_objective",
                        help="val_acc: checkpoints tuned for highest validation accuracy. min_val_loss: checkpoints tuned for lowest validation cross-entropy loss.",
                    )
                    preset_map = {
                        "All evaluated test ligands": "all",
                        "Dataset disagreement (same model: ✓ vs ✗ across TU/TP/UP)": "dataset_disagreement",
                        "Model disagreement (same dataset: ✓ vs ✗ across models)": "model_disagreement",
                        "Custom: Model/Dataset A ✓ AND B ✗": "a_correct_b_wrong",
                        "Any disagreement (at least one ✓ and one ✗)": "any_disagreement",
                        "All models wrong (hardest ligands)": "all_wrong",
                        "All models right": "all_correct",
                    }
                    preset_label = st.selectbox(
                        "Outcome filter",
                        list(preset_map.keys()),
                        index=0,
                        help="Filter test ligands by how models performed across datasets (e.g., find ligands misclassified on TU/TP but solved on UP).",
                    )
                    preset_key = preset_map[preset_label]

                    run_a_id = None
                    run_b_id = None
                    if preset_key == "a_correct_b_wrong":
                        obj_runs = preds.runs_for(objective=pred_objective)
                        run_labels = [r.short_label for r in obj_runs]
                        run_id_by_label = {r.short_label: r.run_id for r in obj_runs}
                        default_a = next(
                            (i for i, lbl in enumerate(run_labels) if lbl == "MinkLoc (UP)"), 0
                        )
                        default_b = next(
                            (i for i, lbl in enumerate(run_labels) if lbl == "MinkLoc (TU)"),
                            min(1, len(run_labels) - 1),
                        )
                        lbl_a = st.selectbox("Correct on (✓)", run_labels, index=default_a)
                        lbl_b = st.selectbox("Wrong on (✗)", run_labels, index=default_b)
                        run_a_id = run_id_by_label[lbl_a]
                        run_b_id = run_id_by_label[lbl_b]

                    pred_allowed = preds.filter_samples(
                        objective=pred_objective,
                        preset=preset_key,
                        run_a_id=run_a_id,
                        run_b_id=run_b_id,
                    )

        # Metadata filters
        fc1, fc2 = st.columns(2)
        with fc1:
            comp_filter = st.selectbox(
                "Ligand code",
                ["All"] + catalog.comp_ids,
                index=0,
                help="3-letter PDB Chemical Component Dictionary code of the exact chemical compound (e.g. ATP, NAG, LMT).",
            )
        with fc2:
            class_filter = st.selectbox(
                "Mapped class",
                ["All"] + catalog.mapped_classes,
                index=0,
                help="Training/evaluation class label after grouping chemically similar ligands into '-like' clusters (or 'rare').",
            )

        split_filter = "All"
        if not in_test_scope and catalog.splits:
            split_filter = st.selectbox("Folder split", ["All"] + catalog.splits, index=0)

        # Compute filtered candidate list
        candidates = catalog.sample_ids
        if pred_allowed is not None:
            candidates = [s for s in candidates if s in pred_allowed]
        if comp_filter != "All":
            candidates = [s for s in candidates if catalog.entries[s]["comp_id"] == comp_filter]
        if class_filter != "All":
            candidates = [s for s in candidates if catalog.entries[s]["mapped_class"] == class_filter]
        if split_filter != "All":
            candidates = [s for s in candidates if catalog.entries[s]["split"] == split_filter]
        if search_q:
            q_low = search_q.lower()
            candidates = [
                s
                for s in candidates
                if q_low in s.lower() or q_low in catalog.entries[s]["mapped_class"].lower()
            ]

        st.caption(f"Matching ligands: **{len(candidates):,}**")

        if not candidates:
            st.warning("No ligands match the current filters. Try clearing search or changing filter.")
            return

        # Keep selected sample stable across widget reruns
        if "selected_sample_id" not in st.session_state or st.session_state.selected_sample_id not in candidates:
            # Prefer a rich organic test ligand as initial default when available
            preferred = next(
                (s for s in ("3JD4_D_603_NAI", "7R46_j_101_LMT", "5FWK_A_725_ATP") if s in candidates),
                candidates[0],
            )
            st.session_state.selected_sample_id = preferred

        cur_idx = candidates.index(st.session_state.selected_sample_id)

        nav1, nav2, nav3 = st.columns(3)
        if nav1.button("◀ Prev", width="stretch"):
            st.session_state.selected_sample_id = candidates[(cur_idx - 1) % len(candidates)]
            st.rerun()
        if nav2.button("🎲 Rand", width="stretch"):
            st.session_state.selected_sample_id = random.choice(candidates)
            st.rerun()
        if nav3.button("Next ▶", width="stretch"):
            st.session_state.selected_sample_id = candidates[(cur_idx + 1) % len(candidates)]
            st.rerun()

        # Windowed dropdown so Streamlit stays snappy even with 66,557 items
        max_dropdown = 500
        if len(candidates) <= max_dropdown:
            dropdown_opts = candidates
        else:
            half = max_dropdown // 2
            start = max(0, min(cur_idx - half, len(candidates) - max_dropdown))
            dropdown_opts = candidates[start : start + max_dropdown]
            if st.session_state.selected_sample_id not in dropdown_opts:
                dropdown_opts = [st.session_state.selected_sample_id] + dropdown_opts

        selected_id = st.selectbox(
            "Select ligand",
            options=dropdown_opts,
            index=dropdown_opts.index(st.session_state.selected_sample_id),
            format_func=lambda sid: f"{sid}  ({catalog.entries[sid]['mapped_class']})",
        )
        if selected_id != st.session_state.selected_sample_id:
            st.session_state.selected_sample_id = selected_id
            st.rerun()
        if len(candidates) > max_dropdown:
            st.caption(f"Showing {len(dropdown_opts)} of {len(candidates):,} — use Search above to jump directly.")

        # ------------------------------------------------------------------
        # View Mode & Styling
        # ------------------------------------------------------------------
        st.divider()
        st.markdown("#### 2. View Layout")
        view_mode = st.radio(
            "Viewport mode",
            ["5-View Synchronized Grid", "Single View"],
            index=0,
        )
        is_five_view = view_mode == "5-View Synchronized Grid"

        layout_key = "grid"
        single_cloud_key = "thresholded"
        if is_five_view:
            layout_label = st.radio(
                "5-View arrangement",
                ["2 + 3 Grid (Raw top / 2000-pt bottom)", "1 × 5 Horizontal Strip"],
                index=0,
            )
            layout_key = "strip" if "Strip" in layout_label else "grid"
        else:
            cloud_choices = {spec.label: spec.key for spec in CLOUD_SPECS}
            cloud_choices["Chemical Structure Only (No Cloud)"] = "none"
            chosen_lbl = st.selectbox("Background point cloud", list(cloud_choices.keys()), index=1)
            single_cloud_key = cloud_choices[chosen_lbl]

        st.divider()
        st.markdown("#### 3. Chemical Structure")
        chem_rep_map = {
            "Ball & Stick": "ball_and_stick",
            "Sticks (Licorice)": "sticks",
            "Space-filling (VdW)": "vdw",
            "Wireframe": "wireframe",
        }
        chem_rep = chem_rep_map[
            st.selectbox(
                "Representation",
                list(chem_rep_map.keys()),
                index=0,
                help="Ball & Stick: spheres at atoms + single/double/triple/aromatic bonds. Sticks: uniform cylinders. Space-filling: full Van der Waals atomic sizes. Wireframe: thin lines.",
            )
        ]
        carbon_map = {
            "Dark Slate": "slate",
            "PyMOL Green": "green",
            "Light Silver": "silver",
            "Cyan": "cyan",
        }
        carbon_color = carbon_map[
            st.selectbox(
                "Carbon color",
                list(carbon_map.keys()),
                index=0,
                help="Color used for Carbon (C) atoms. Other elements follow standard CPK chemistry colors (O=red, N=blue, S=yellow, P=orange).",
            )
        ]
        c_t1, c_t2 = st.columns(2)
        show_molecule = c_t1.checkbox("Show molecule", value=True)
        show_labels = c_t2.checkbox("Atom labels", value=False)
        c_t3, c_t4 = st.columns(2)
        show_hydrogens = c_t3.checkbox("Hydrogens", value=False)
        show_box = c_t4.checkbox("Voxel box", value=False)

        st.divider()
        st.markdown("#### 4. Point Cloud (Background)")
        cloud_mode_map = {
            "Points (Fast GPU)": "points",
            "Lit Spheres": "spheres",
            "Smoothed Isosurface": "isosurface",
        }
        cloud_mode = cloud_mode_map[
            st.radio(
                "Cloud rendering",
                list(cloud_mode_map.keys()),
                index=0,
                help="Points: fast GPU circles (best for 100k+ raw voxels). Lit Spheres: 3D shaded spheres. Smoothed Isosurface: ChimeraX-style nested density contours.",
            )
        ]

        cmap_map = {
            "Ice / Cyan": "ice",
            "Viridis": "viridis",
            "Plasma": "plasma",
            "Cividis": "cividis",
            "Inferno": "inferno",
            "Coolwarm": "coolwarm",
            "Slate / Gray": "slate",
        }
        colormap = cmap_map[
            st.selectbox(
                "Density colormap",
                list(cmap_map.keys()),
                index=0,
                help="Color palette mapping low-to-high cryo-EM density values across the point cloud.",
            )
        ]
        cloud_opacity = st.slider(
            "Cloud opacity",
            0.05,
            1.0,
            0.65,
            0.05,
            help="Overall transparency of the point cloud background (lower makes the chemical structure inside easier to see).",
        )
        density_alpha = st.checkbox(
            "Density-weighted opacity",
            value=True,
            help="Makes low-density background noise faint so the chemical structure remains clearly visible inside raw blobs.",
        )
        floor_pct = st.slider(
            "Display floor (% of max density)",
            0.0,
            50.0,
            0.0,
            1.0,
            help="Hides low-density voxels below this fraction of each cloud's max (display only).",
        )
        point_size = st.slider("Point size", 1.5, 10.0, 4.5, 0.5) if cloud_mode == "points" else 4.5
        sphere_radius = st.slider("Sphere radius (Å)", 0.05, 0.35, 0.14, 0.01) if cloud_mode == "spheres" else 0.14
        raw_cap_map = {"20,000 pts": 20000, "50,000 pts (Recommended)": 50000, "100,000 pts": 100000, "All points": 0}
        raw_max_points = raw_cap_map[
            st.selectbox(
                "Raw cloud display cap",
                list(raw_cap_map.keys()),
                index=1,
                help="Thins dense raw blobs (>100k voxels) for display only; sparse 2000-pt clouds always show every point.",
            )
        ]

        st.divider()
        st.markdown("#### 5. Canvas & Paths")
        theme_label = st.radio("Canvas background", ["Light (Papers/Slides)", "Dark"], horizontal=True, index=0)
        theme = "dark" if theme_label == "Dark" else "light"
        default_h = 720 if is_five_view else 640
        viewport_height = st.slider("Viewer height (px)", 480, 960, default_h, 20)
        auto_fix_mismatch = st.checkbox(
            "Auto-co-orient mismatched clouds",
            value=True,
            help="When thresholded files have a different grid shape than NoThresholdBlobs (e.g. a PDB chain-case collision such as chain 'z' vs 'Z' in ajurga's folder), automatically detect the actual chain and rigidly rotate/align all 5 clouds onto the same molecule pose.",
        )

        with st.expander("Dataset directories & cache"):
            for spec in CLOUD_SPECS:
                d = catalog.dirs[spec.key]
                status = "✅" if d.exists() else "❌"
                st.caption(f"{status} **{spec.short_label}**: `{d}`")
            if st.button("Rebuild dataset index", width="stretch"):
                build_or_load_catalog(force_rebuild=True)
                st.cache_resource.clear()
                st.rerun()

    # ------------------------------------------------------------------
    # Load Selected Ligand Structure + Point Clouds
    # ------------------------------------------------------------------
    entry = catalog.entries[selected_id]
    pdb_id = entry["pdb_id"]
    chain = entry["chain"]
    resseq = entry["resseq"]
    comp_id = entry["comp_id"]
    mapped_class = entry["mapped_class"]

    ref_path = catalog.resolve_path(selected_id, "no_threshold") or catalog.resolve_path(selected_id, "thresholded")
    aligned: AlignedLigand | None = None
    chem_error: str | None = None
    if ref_path is not None:
        try:
            with st.spinner(f"Fetching & aligning real PDB structure for {selected_id}..."):
                aligned = get_aligned_ligand(selected_id, pdb_id, chain, resseq, comp_id, str(ref_path))
        except Exception as exc:
            chem_error = str(exc)

    # Load all 5 clouds (fast cached load)
    loaded_clouds: dict[str, CloudData] = {}
    cloud_paths: dict[str, Path | None] = {}
    for spec in CLOUD_SPECS:
        p = catalog.resolve_path(selected_id, spec.key)
        cloud_paths[spec.key] = p
        if p is not None and p.exists():
            cap = raw_max_points if spec.is_raw else 0
            loaded_clouds[spec.key] = get_cloud_cached(str(p), spec.key, floor_pct / 100.0, cap)

    shape_xyz = next(iter(loaded_clouds.values())).shape_xyz if loaded_clouds else (60, 60, 60)

    # Detect grid-shape mismatches between unthresholded and thresholded clouds (e.g. chain-case swap z <-> Z)
    ref_cloud = loaded_clouds.get("no_threshold") or (next(iter(loaded_clouds.values())) if loaded_clouds else None)
    mismatch_notice: str | None = None
    if aligned is not None and ref_cloud is not None and ref_path is not None:
        mismatched_keys = [
            k for k, c in loaded_clouds.items() if c.shape_zyx != ref_cloud.shape_zyx
        ]
        if mismatched_keys:
            # Prefer dense thresholded blob as the alignment reference for the mismatched group
            alt_ref_key = "thresholded" if "thresholded" in mismatched_keys else mismatched_keys[0]
            alt_ref_path = cloud_paths.get(alt_ref_key)
            alt_shape_zyx = loaded_clouds[alt_ref_key].shape_zyx
            if alt_ref_path is not None and alt_ref_path.exists():
                co_orient = get_mismatched_co_orientation(
                    selected_id, pdb_id, chain, resseq, comp_id, str(ref_path), str(alt_ref_path)
                )
                affected_labels = ", ".join(CLOUD_SPEC_BY_KEY[k].short_label for k in mismatched_keys)
                if auto_fix_mismatch:
                    for k in mismatched_keys:
                        if loaded_clouds[k].shape_zyx == alt_shape_zyx:
                            loaded_clouds[k] = apply_rigid_transform_to_cloud(loaded_clouds[k], co_orient)
                if co_orient.is_chain_swap:
                    action_txt = (
                        f"Automatically co-oriented **{affected_labels}** from chain `{co_orient.detected_chain}` "
                        f"onto chain `{chain}` (proper 3D Kabsch rotation, RMSD `{co_orient.rmsd:.2f} Å`) so all 5 synced views match."
                        if auto_fix_mismatch
                        else "Auto-co-orientation is disabled in the sidebar, so raw unrotated files from disk are shown."
                    )
                    mismatch_notice = (
                        f"**Dataset chain-case mismatch detected on disk:** `NoThreshold` has grid `{ref_cloud.shape_zyx}` "
                        f"(PDB chain `{chain}`), whereas **{affected_labels}** have grid `{alt_shape_zyx}` — matching PDB chain "
                        f"**`{co_orient.detected_chain}`** (likely a case-insensitive filename collision when unpacking `cryoem_blobs`). "
                        f"{action_txt}"
                    )
                else:
                    action_txt = (
                        f"Automatically re-centered **{affected_labels}** onto the shared molecule frame."
                        if auto_fix_mismatch
                        else "Auto-co-orientation is disabled in the sidebar."
                    )
                    mismatch_notice = (
                        f"**Different crop box detected on disk:** `NoThreshold` has grid `{ref_cloud.shape_zyx}` "
                        f"while **{affected_labels}** have grid `{alt_shape_zyx}`. {action_txt}"
                    )

    # Header bar with hover tooltips on every metadata badge
    chem_title = aligned.structure.metadata.name if aligned else comp_id
    st.markdown(f"### `{selected_id}` — {chem_title}")
    meta_html_bits = [
        _hover_span(
            f'<b>PDB:</b> <a href="https://www.rcsb.org/structure/{html_lib.escape(pdb_id)}" target="_blank">{html_lib.escape(pdb_id)}</a>',
            "4-character Protein Data Bank (PDB) entry ID of the cryo-EM structure containing this ligand. Click to open on RCSB.org.",
        ),
        _hover_span(
            f"<b>Chain:</b> <code>{html_lib.escape(chain)}</code>",
            "Chain identifier within the PDB structure where this ligand is bound.",
        ),
        _hover_span(
            f"<b>Res:</b> <code>{html_lib.escape(resseq)}</code>",
            "Residue sequence number identifying this specific ligand copy inside the chain.",
        ),
        _hover_span(
            f'<b>Ligand:</b> <a href="https://www.rcsb.org/ligand/{html_lib.escape(comp_id)}" target="_blank">{html_lib.escape(comp_id)}</a>',
            "3-letter Chemical Component Dictionary (CCD) code of this exact chemical molecule. Click to view on RCSB.org.",
        ),
        _hover_span(
            f"<b>Class:</b> <code>{html_lib.escape(mapped_class)}</code>",
            "Target class label used in ML training/evaluation (similar ligands are grouped into '-like' clusters; infrequent ones into 'rare').",
        ),
    ]
    if aligned is not None:
        shift_ang = tuple(round(v * VOXEL_SIZE_ANGSTROM, 2) for v in aligned.xcorr_shift_voxels_zyx[::-1])
        src_pretty = {
            "rcsb_modelserver_auth": "RCSB PDB (experimental)",
            "rcsb_modelserver_label": "RCSB PDB (experimental)",
            "rcsb_modelserver_auth_anycomp": "RCSB PDB (experimental)",
            "rcsb_ccd_ideal": "RCSB CCD (ideal fallback)",
        }.get(aligned.structure.source, aligned.structure.source)
        meta_html_bits.append(
            _hover_span(
                f"<b>Structure:</b> {html_lib.escape(src_pretty)}",
                "Origin of the 3D atomic coordinates and covalent bonds. 'RCSB PDB (experimental)' means the exact 3D conformer from this cryo-EM entry.",
            )
        )
        meta_html_bits.append(
            _hover_span(
                f"<b>Auto-alignment:</b> {aligned.heavy_in_density_frac*100:.0f}% atoms in density (Δ={shift_ang} Å)",
                "Share of heavy (non-hydrogen) atoms falling inside positive NoThresholdBlobs density after automatic 0.2 Å/voxel alignment and 3D FFT cross-correlation shift Δ (1 Å = 0.1 nm).",
            )
        )
    st.markdown(
        '<div style="font-size:0.86rem;color:#475569;margin-top:-6px;margin-bottom:8px;line-height:1.8;">'
        + " &nbsp;·&nbsp; ".join(meta_html_bits)
        + "</div>",
        unsafe_allow_html=True,
    )

    if chem_error:
        st.warning(f"Chemical structure could not be fetched ({chem_error}). Showing point clouds only.")
    if mismatch_notice and not presentation_mode:
        st.warning(mismatch_notice, icon="⚠️")

    # Assemble panels for Three.js viewer
    if is_five_view:
        panels_list: list[CloudData | None] = [loaded_clouds.get(spec.key) for spec in CLOUD_SPECS]
        export_name = f"{selected_id}_5views_{cloud_mode}"
    else:
        if single_cloud_key == "none":
            panels_list = [None]
            export_name = f"{selected_id}_molecule"
        else:
            panels_list = [loaded_clouds.get(single_cloud_key)]
            export_name = f"{selected_id}_{single_cloud_key}_{cloud_mode}"

    dataset_badges = (
        preds.get_dataset_badges(selected_id, objective=pred_objective)
        if (not presentation_mode and selected_id in preds.sample_id_set)
        else {}
    )

    viewer_options: dict[str, Any] = {
        "layout": layout_key,
        "theme": theme,
        "chem_rep": chem_rep,
        "carbon_color": carbon_color,
        "show_molecule": show_molecule,
        "show_labels": show_labels,
        "show_hydrogens": show_hydrogens,
        "show_box": show_box,
        "cloud_mode": cloud_mode,
        "colormap": colormap,
        "cloud_opacity": cloud_opacity,
        "density_alpha": density_alpha,
        "point_size": point_size,
        "sphere_radius": sphere_radius,
        "presentation_mode": presentation_mode,
    }

    html = build_viewer_html(
        aligned=aligned,
        clouds=panels_list,
        shape_xyz=shape_xyz,
        options=viewer_options,
        height=viewport_height,
        export_filename=export_name,
        dataset_badges=dataset_badges,
    )
    components.html(html, height=viewport_height + 10)

    # ------------------------------------------------------------------
    # Collapsible 2D Structure, Ligand Metadata & Desktop Export Card
    # ------------------------------------------------------------------
    with st.expander("🧪 2D Chemical Structure, Ligand Metadata & PyMOL/ChimeraX Export", expanded=not presentation_mode):
        col_svg, col_info, col_clouds = st.columns([1.1, 1.4, 1.5])

        with col_svg:
            svg = get_2d_svg_cached(comp_id)
            if svg:
                b64_svg = base64.b64encode(svg.encode("utf-8")).decode("ascii")
                st.markdown(
                    f'<div style="background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;text-align:center;">'
                    f'<img src="data:image/svg+xml;base64,{b64_svg}" style="max-width:100%;max-height:210px;" />'
                    f'<div style="font-size:11px;color:#64748b;margin-top:4px;">2D Chemical Diagram ({comp_id})</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.info(f"2D diagram unavailable for `{comp_id}`.")

        with col_info:
            info_lines = []
            if aligned is not None:
                m = aligned.structure.metadata
                heavy_n = sum(1 for a in aligned.structure.atoms if a.element != "H")
                info_lines.append(
                    _hover_stat_line(
                        "Name",
                        html_lib.escape(m.name),
                        "Official IUPAC / PDB Chemical Component Dictionary name of this molecule.",
                    )
                )
                if m.formula:
                    info_lines.append(
                        _hover_stat_line(
                            "Formula",
                            f"<code>{html_lib.escape(m.formula)}</code>",
                            "Molecular formula listing the count of each chemical element in the ligand (e.g. C10 H16 N5 O13 P3).",
                        )
                    )
                if m.formula_weight:
                    info_lines.append(
                        _hover_stat_line(
                            "Molecular weight",
                            f"{m.formula_weight:.2f} Da",
                            "Total mass of one molecule in Daltons (Da, equivalent to g/mol). 1 Da is roughly the mass of one hydrogen atom.",
                        )
                    )
                info_lines.append(
                    _hover_stat_line(
                        "Geometry",
                        f"{len(aligned.structure.atoms)} atoms ({heavy_n} heavy), "
                        f"{len(aligned.structure.bonds)} bonds (<code>{html_lib.escape(aligned.structure.bonds_source)}</code>)",
                        "Total atoms present in the PDB entry, count of non-hydrogen (heavy) atoms, and covalent bonds connecting them. 'chem_comp_bond' uses exact RCSB bond orders (single/double/triple/aromatic).",
                    )
                )
            info_lines.append(
                _hover_stat_line(
                    "Voxel grid",
                    f"<code>{shape_xyz[0]} × {shape_xyz[1]} × {shape_xyz[2]}</code> voxels "
                    f"(<code>{shape_xyz[0]*VOXEL_SIZE_ANGSTROM:.1f} × {shape_xyz[1]*VOXEL_SIZE_ANGSTROM:.1f} × "
                    f"{shape_xyz[2]*VOXEL_SIZE_ANGSTROM:.1f}</code> Å at 0.2 Å/voxel)",
                    "3D bounding grid dimensions of the extracted cryo-EM density cutout, in voxels and physical Ångströms (1 Å = 0.1 nm; each voxel is a 0.2 Å cube).",
                )
            )
            in_eval = "✅ In evaluated test set (13,172)" if selected_id in preds.sample_id_set else "Not in CSV test set"
            info_lines.append(
                _hover_stat_line(
                    "Evaluation status",
                    f"{in_eval} &nbsp;·&nbsp; <b>Ajurga split:</b> <code>{html_lib.escape(entry['split'] or 'n/a')}</code>",
                    "Shows whether this ligand is part of the 13,172-ligand held-out test set in checkpoint_predictions/, and which subdirectory (train/val/test) holds it in ajurga's preprocessed folders.",
                )
            )
            st.markdown("".join(info_lines), unsafe_allow_html=True)
            if aligned is not None:
                st.markdown(_element_legend_html(aligned, carbon_color, show_hydrogens), unsafe_allow_html=True)

        with col_clouds:
            cloud_summary = []
            for spec in CLOUD_SPECS:
                c = loaded_clouds.get(spec.key)
                if c is not None:
                    cloud_summary.append(
                        {
                            "Point Cloud": spec.label,
                            "Total Pts": f"{c.total_nonzero:,}",
                            "Displayed": f"{c.displayed_count:,}",
                            "Density Range": f"[{c.vmin:.3f}, {c.vmax:.3f}]",
                        }
                    )
            if cloud_summary:
                st.dataframe(
                    pd.DataFrame(cloud_summary),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Point Cloud": st.column_config.TextColumn(
                            "Point Cloud",
                            help="Name of the cryo-EM density dataset variant (raw dense grids vs. 2,000-point preprocessed clouds).",
                        ),
                        "Total Pts": st.column_config.TextColumn(
                            "Total Pts",
                            help="Total number of positive (non-zero) voxels/points stored in this .npz file before display thinning.",
                        ),
                        "Displayed": st.column_config.TextColumn(
                            "Displayed",
                            help="Number of points currently rendered in the 3D viewport after applying the Display floor and Raw cloud display cap.",
                        ),
                        "Density Range": st.column_config.TextColumn(
                            "Density Range",
                            help="Minimum and maximum positive cryo-EM density values among the displayed points (higher = stronger signal).",
                        ),
                    },
                )

            if aligned is not None:
                if st.button("📦 Prepare PyMOL / ChimeraX Bundle (.zip)", width="stretch"):
                    with st.spinner("Generating aligned CIF, MRC maps, PDB clouds & scripts..."):
                        zip_bytes = build_desktop_bundle_zip(selected_id, aligned, cloud_paths, loaded_clouds)
                    st.download_button(
                        label="⬇️ Download ZIP (PyMOL .pml + ChimeraX .cxc)",
                        data=zip_bytes,
                        file_name=f"{selected_id}_pymol_chimerax_bundle.zip",
                        mime="application/zip",
                        width="stretch",
                    )

    # ------------------------------------------------------------------
    # Hideable Model Prediction Comparison Panel (from checkpoint_predictions/*.csv)
    # ------------------------------------------------------------------
    if not presentation_mode and selected_id in preds.sample_id_set:
        st.divider()
        true_cls_val = preds.true_classes.get(selected_id, "")
        st.markdown(
            f"#### 📊 Model Performance Comparison (`{pred_objective}`) — True class: `{true_cls_val}`"
        )
        st.caption(
            "**Click any prediction cell below** to open a synchronized 3D popout comparing the true ligand against the "
            "predicted class at exact 1:1 Ångström scale inside that dataset's point cloud. "
            "Percentages show **model certainty for the #1 predicted class**; `#Rank` shows where the **true class** ranked. "
            "Toggle **Presentation Mode** in the sidebar to hide this section."
        )

        # Interactive clickable Model x Dataset (TU / TP / UP) grid
        obj_runs = preds.runs_for(objective=pred_objective)
        models_present = sorted(
            {r.model for r in obj_runs if selected_id in preds.records[r.run_id]},
            key=lambda m: ({"MinkLoc": 0, "radialCNN": 1, "spectral-2k": 2, "spectral-4k": 3, "spectral-10k": 4, "spectral-25k": 5}.get(m, 99), m),
        )
        ds_cols_order = ["TU", "TP", "UP"]
        run_lookup = {(r.model, r.dataset): r for r in obj_runs}

        # Collect distinct wrong predictions for optional multi-class compare shortcut
        distinct_wrong: list[str] = []
        for r in obj_runs:
            rec = preds.records[r.run_id].get(selected_id)
            if rec and not rec[3] and rec[0] not in distinct_wrong and rec[0].lower() != "rare":
                distinct_wrong.append(rec[0])

        # Header row with hover explanations
        hdr = st.columns([1.2, 1.0, 1.0, 1.0])
        hdr[0].markdown(
            _hover_span(
                "<b>Model</b>",
                "3D neural network architecture evaluated on the held-out test set (MinkLoc, radialCNN, or spectral networks with 2k–25k points).",
            ),
            unsafe_allow_html=True,
        )
        ds_tips = {
            "TU": "Thresholded Uniform (2,000 pts): thresholded blob sampled on a uniform 3D grid. Format: ✓/✗ Predicted · Certainty% (for predicted class) · #TrueRank.",
            "TP": "Thresholded Probabilistic (2,000 pts): thresholded blob sampled proportionally to density. Format: ✓/✗ Predicted · Certainty% (for predicted class) · #TrueRank.",
            "UP": "Unthresholded Probabilistic (2,000 pts): full unthresholded blob sampled proportionally to density. Format: ✓/✗ Predicted · Certainty% (for predicted class) · #TrueRank.",
        }
        for col_i, ds in enumerate(ds_cols_order, start=1):
            hdr[col_i].markdown(_hover_span(f"<b>{ds}</b>", ds_tips[ds]), unsafe_allow_html=True)

        clicked_cell: tuple[str, str, str, float, int] | None = None
        for m_name in models_present:
            row_cols = st.columns([1.2, 1.0, 1.0, 1.0])
            row_cols[0].markdown(f"<div style='padding-top:6px;font-weight:600;'>{html_lib.escape(m_name)}</div>", unsafe_allow_html=True)
            for col_i, ds in enumerate(ds_cols_order, start=1):
                r_meta = run_lookup.get((m_name, ds))
                rec = preds.records[r_meta.run_id].get(selected_id) if r_meta else None
                if rec is None:
                    row_cols[col_i].markdown("<div style='padding-top:6px;color:#94a3b8;text-align:center;'>—</div>", unsafe_allow_html=True)
                else:
                    pred_cls, cert, rank, ok = rec
                    icon = "✅" if ok else "❌"
                    btn_lbl = f"{icon} {pred_cls} · {cert*100:.0f}% (#{rank})"
                    btn_help = (
                        f"{m_name} on {ds}: predicted {pred_cls} with {cert*100:.1f}% certainty "
                        f"(probability of {pred_cls}, the #1 predicted class). "
                        f"True class {true_cls_val} ranked #{rank}. "
                        f"Click to compare {true_cls_val} vs {pred_cls} inside this {ds} point cloud!"
                    )
                    if row_cols[col_i].button(
                        btn_lbl,
                        key=f"pred_btn_{selected_id}_{pred_objective}_{m_name}_{ds}",
                        help=btn_help,
                        width="stretch",
                        disabled=(aligned is None),
                    ):
                        clicked_cell = (m_name, ds, pred_cls, cert, rank)

        if distinct_wrong and aligned is not None:
            if st.button(
                f"🔍 Compare true `{comp_id}` against all distinct wrong predictions ({', '.join(distinct_wrong[:3])})",
                key=f"compare_all_wrong_{selected_id}",
                help="Opens a synchronized multi-panel popout comparing the true ligand side-by-side with all distinct misclassified structures in the same point cloud.",
            ):
                first_w = distinct_wrong[0]
                open_prediction_comparison_dialog(
                    sample_id=selected_id,
                    true_aligned=aligned,
                    model_name="Multiple models",
                    dataset_code="UP",
                    true_class=true_cls_val,
                    predicted_class=first_w,
                    certainty=0.0,
                    true_rank=2,
                    loaded_clouds=loaded_clouds,
                    shape_xyz=shape_xyz,
                    base_viewer_options=viewer_options,
                    catalog=catalog,
                    extra_predicted_classes=distinct_wrong[1:4],
                )

        if clicked_cell is not None and aligned is not None:
            m_name, ds, pred_cls, cert, rank = clicked_cell
            open_prediction_comparison_dialog(
                sample_id=selected_id,
                true_aligned=aligned,
                model_name=m_name,
                dataset_code=ds,
                true_class=true_cls_val,
                predicted_class=pred_cls,
                certainty=cert,
                true_rank=rank,
                loaded_clouds=loaded_clouds,
                shape_xyz=shape_xyz,
                base_viewer_options=viewer_options,
                catalog=catalog,
            )

        with st.expander("Full prediction details (all objectives & models)"):
            full_df = preds.get_sample_rows(selected_id, objective=None)
            if not full_df.empty:
                full_df["Certainty"] = (full_df["Certainty"] * 100.0).map(lambda x: f"{x:.1f}%")
                st.dataframe(
                    full_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Model": st.column_config.TextColumn(
                            "Model",
                            help="3D neural network architecture name (MinkLoc, radialCNN, spectral-2k/4k/10k/25k).",
                        ),
                        "Dataset": st.column_config.TextColumn(
                            "Dataset",
                            help="Point-cloud preprocessing variant: TU (Thresholded Uniform), TP (Thresholded Probabilistic), or UP (Unthresholded Probabilistic).",
                        ),
                        "Objective": st.column_config.TextColumn(
                            "Objective",
                            help="Validation metric used to select the checkpoint: val_acc (best validation accuracy) or min_val_loss (lowest validation cross-entropy loss).",
                        ),
                        "True Class": st.column_config.TextColumn(
                            "True Class",
                            help="Ground-truth ligand class label from the test set.",
                        ),
                        "Predicted": st.column_config.TextColumn(
                            "Predicted",
                            help="Top-1 ligand class predicted by this model.",
                        ),
                        "Correct": st.column_config.CheckboxColumn(
                            "Correct",
                            help="Checked if the model's top-1 Predicted class matches the True Class.",
                        ),
                        "Certainty": st.column_config.TextColumn(
                            "Certainty",
                            help="Model's softmax probability (0–100%) assigned to its #1 Predicted class (NOT the true class when wrong).",
                        ),
                        "True Rank": st.column_config.NumberColumn(
                            "True Rank",
                            help="1-based position of the True Class in the model's sorted class probabilities (#1 = top-1 correct; #2 = runner-up; lower is better).",
                            format="#%d",
                        ),
                    },
                )
    elif not presentation_mode and in_test_scope:
        st.info("This ligand has no prediction CSV rows.")


render_page()
