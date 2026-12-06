"""Dedicated 3D Point-Cloud Explainability (XAI) Explorer page.

Supports synchronized multi-panel Three.js comparisons across:
1. All 4 perturbation methods (3D RISE/OccAM, Spherical Occlusion, PointLIME/SMILE, PointKernelSHAP)
2. Multiple model architectures (MinkLoc, Spectral/e3nn, RadialCNN)
3. All 3 preprocessed datasets (TU, TP, UP)
4. Predicted-class vs. True-class attributions on misclassified ligands
plus Deletion/Insertion faithfulness curves and aggregate dataset-wide benchmarks.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualizations.chemistry import (
    AlignedLigand,
    add_missing_hydrogens,
    apply_rigid_transform_to_cloud,
)
from src.visualizations.data_index import CLOUD_SPECS, CloudData
from src.visualizations.ui_common import (
    get_aligned_ligand,
    get_cloud_cached,
    get_dataset_catalog,
    get_mismatched_co_orientation,
    get_xai_catalog,
)
from src.visualizations.viewer_builder import build_viewer_html
from src.visualizations.xai_index import (
    DIVERGING_CMAPS,
    METHOD_LABELS,
    METHODS,
    MODEL_DISPLAY_NAMES,
    build_ins_del_figure,
    format_flag_chips,
    to_signed_cloud,
)
from src.xai import DATASET_TO_CLOUD_KEY

try:
    st.set_page_config(layout="wide", page_title="XAI Explorer", page_icon="🧠")
except st.errors.StreamlitAPIException:
    pass


def _load_aligned_clouds(
    catalog,
    sample_id: str,
    show_hydrogens: bool,
) -> tuple[AlignedLigand | None, dict[str, CloudData], tuple[int, int, int]]:
    entry = catalog.entries[sample_id]
    ref_path = catalog.resolve_path(sample_id, "no_threshold") or catalog.resolve_path(
        sample_id, "thresholded"
    )
    aligned: AlignedLigand | None = None
    if ref_path is not None:
        try:
            aligned = get_aligned_ligand(
                sample_id,
                entry["pdb_id"],
                entry["chain"],
                entry["resseq"],
                entry["comp_id"],
                str(ref_path),
            )
            if show_hydrogens:
                aligned = add_missing_hydrogens(aligned)
        except Exception:
            aligned = None

    loaded: dict[str, CloudData] = {}
    cloud_paths: dict[str, Path | None] = {}
    for spec in CLOUD_SPECS:
        p = catalog.resolve_path(sample_id, spec.key)
        cloud_paths[spec.key] = p
        if p is not None and p.exists():
            cap = 20000 if spec.is_raw else 0
            loaded[spec.key] = get_cloud_cached(str(p), spec.key, 0.0, cap)

    shape_xyz = next(iter(loaded.values())).shape_xyz if loaded else (60, 60, 60)

    # Preserve Kabsch co-orientation for chain-case mismatched clouds (point order untouched!)
    ref_cloud = loaded.get("no_threshold") or (next(iter(loaded.values())) if loaded else None)
    if aligned is not None and ref_cloud is not None and ref_path is not None:
        mismatched = [k for k, c in loaded.items() if c.shape_zyx != ref_cloud.shape_zyx]
        if mismatched:
            alt_key = "thresholded" if "thresholded" in mismatched else mismatched[0]
            alt_path = cloud_paths.get(alt_key)
            alt_shape = loaded[alt_key].shape_zyx
            if alt_path is not None and alt_path.exists():
                co_orient = get_mismatched_co_orientation(
                    sample_id,
                    entry["pdb_id"],
                    entry["chain"],
                    entry["resseq"],
                    entry["comp_id"],
                    str(ref_path),
                    str(alt_path),
                )
                for k in mismatched:
                    if loaded[k].shape_zyx == alt_shape:
                        loaded[k] = apply_rigid_transform_to_cloud(loaded[k], co_orient)

    return aligned, loaded, shape_xyz


def render_page() -> None:
    catalog = get_dataset_catalog()
    xai = get_xai_catalog()

    st.title("🧠 3D Point-Cloud Explainability (XAI) Explorer")
    if not xai.has_data:
        st.warning(
            "No precomputed XAI maps found in `xai_maps/` yet.\n\n"
            "Run the CLI to compute a verification sample:\n"
            "```bash\n"
            "uv run -m src.scripts.compute_xai --sample-set curated --n-samples 30 --objective val_acc\n"
            "```"
        )
        return

    all_df = xai.all_metrics_df()
    # Check if any store is using temporary val_acc checkpoints
    objectives_present = sorted({st_r.objective for st_r in xai.stores.values()})
    if "val_acc" in objectives_present:
        st.info(
            "Currently displaying XAI maps computed on temporary **`val_acc`** checkpoints "
            "(`final_models_original_pipeline/` + `minkloc/accuracy-optimized/`). "
            "Re-running `compute_xai --objective min_val_loss` will swap these seamlessly once all `min_val_loss` checkpoints are ready.",
            icon="ℹ️",
        )

    tab_inspect, tab_bench = st.tabs(["🔍 Ligand XAI Inspector", "📊 Faithfulness Benchmark Summary"])

    # ------------------------------------------------------------------
    # Sidebar: Sample Picker & 3D Style Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🧠 XAI Explorer")
        comp_mode = st.radio(
            "Comparison layout",
            [
                "Compare 4 Methods",
                "Compare Models",
                "Compare Datasets (TU / TP / UP)",
                "Predicted vs. True (Misclassified)",
            ],
            index=0,
            key="xai_comp_mode",
        )

        st.divider()
        st.markdown("#### 1. Filter Precomputed Ligands")
        # Build per-sample status lookup from pred rows
        pred_df = all_df[all_df["target_kind"] == "pred"] if not all_df.empty else pd.DataFrame()
        mis_sids = (
            set(pred_df.loc[pred_df["is_misclassified"] == True, "sample_id"].astype(str))  # noqa: E712
            if not pred_df.empty
            else set()
        )
        flagged_sids = (
            set(
                pred_df.loc[
                    (pred_df["is_flat_attribution"] == True)  # noqa: E712
                    | (pred_df["is_default_prediction"] == True)  # noqa: E712
                    | (pred_df["is_small_cloud"] == True),  # noqa: E712
                    "sample_id",
                ].astype(str)
            )
            if not pred_df.empty
            else set()
        )

        status_filter = st.selectbox(
            "Outcome / diagnostic filter",
            [
                "All precomputed ligands",
                f"Misclassified on ≥1 model ({len(mis_sids)})",
                f"Flagged diagnostics ({len(flagged_sids)})",
            ],
            index=1 if comp_mode.startswith("Predicted vs.") and mis_sids else 0,
            key="xai_status_filter",
        )

        class_by_sid = {
            sid: catalog.entries[sid]["mapped_class"]
            for sid in xai.sample_ids
            if sid in catalog.entries
        }
        avail_classes = sorted(set(class_by_sid.values()))
        cls_pick = st.selectbox("Ligand class", ["All"] + avail_classes, index=0, key="xai_cls_pick")

        candidates = list(xai.sample_ids)
        if status_filter.startswith("Misclassified"):
            candidates = [s for s in candidates if s in mis_sids]
        elif status_filter.startswith("Flagged"):
            candidates = [s for s in candidates if s in flagged_sids]
        if cls_pick != "All":
            candidates = [s for s in candidates if class_by_sid.get(s) == cls_pick]

        if not candidates:
            st.warning("No precomputed ligands match the current filter.")
            return

        if st.session_state.get("xai_selected_sid") not in candidates:
            st.session_state["xai_selected_sid"] = candidates[0]
            st.session_state["xai_sid_select"] = candidates[0]

        cur_idx = candidates.index(st.session_state["xai_selected_sid"])

        def _set_sid(val: str) -> None:
            st.session_state["xai_selected_sid"] = val
            st.session_state["xai_sid_select"] = val

        def _rand_sid() -> None:
            pick = random.choice(candidates)
            if len(candidates) > 1 and pick == st.session_state["xai_selected_sid"]:
                pick = candidates[(cur_idx + 1) % len(candidates)]
            _set_sid(pick)

        n1, n2, n3 = st.columns(3)
        n1.button("◀ Prev", width="stretch", on_click=_set_sid, args=(candidates[(cur_idx - 1) % len(candidates)],))
        n2.button("🎲 Rand", width="stretch", on_click=_rand_sid)
        n3.button("Next ▶", width="stretch", on_click=_set_sid, args=(candidates[(cur_idx + 1) % len(candidates)],))

        selected_sid = st.selectbox(
            f"Ligand ({len(candidates)} precomputed)",
            candidates,
            index=cur_idx,
            key="xai_sid_select",
            on_change=lambda: st.session_state.update(
                {"xai_selected_sid": st.session_state["xai_sid_select"]}
            ),
        )

        st.divider()
        st.markdown("#### 2. XAI Visual Settings")
        cmap_key = DIVERGING_CMAPS[
            st.selectbox("Diverging palette", list(DIVERGING_CMAPS.keys()), index=0, key="xai_exp_cmap")
        ]
        clip_pct = float(
            st.slider(
                "Symmetric clip percentile",
                90,
                100,
                98,
                1,
                key="xai_exp_clip",
                help="Sets ±scale to percentile(|attribution|) for each panel.",
            )
        )
        imp_alpha = st.checkbox("Importance-weighted opacity", value=True, key="xai_exp_imp_alpha")
        cloud_opacity = st.slider("Cloud opacity", 0.15, 1.0, 0.80, 0.05, key="xai_exp_op")
        point_size = st.slider("Point size", 2.0, 10.0, 5.5, 0.5, key="xai_exp_pt")
        cloud_mode = st.radio(
            "Point style",
            ["points", "spheres"],
            horizontal=True,
            format_func=lambda m: "GPU Points" if m == "points" else "Lit Spheres",
            key="xai_exp_style",
        )
        show_molecule = st.checkbox("Show aligned PDB molecule", value=True, key="xai_exp_mol")
        show_hydrogens = st.checkbox("Show hydrogens", value=False, key="xai_exp_h")
        theme = "dark" if st.radio("Background", ["Light", "Dark"], horizontal=True, key="xai_exp_theme") == "Dark" else "light"
        viewer_height = st.slider("Viewer height (px)", 460, 880, 620, 20, key="xai_exp_hpx")

        if st.button("Reload XAI catalog from disk", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

    # ------------------------------------------------------------------
    # Tab 1: Ligand XAI Inspector
    # ------------------------------------------------------------------
    with tab_inspect:
        entry = catalog.entries[selected_sid]
        col_head, col_jump = st.columns([4, 1.2])
        with col_head:
            st.markdown(
                f"### `{selected_sid}` — Class `{entry['mapped_class']}` "
                f"(PDB `{entry['pdb_id']}` · Chain `{entry['chain']}` · Ligand `{entry['comp_id']}`)"
            )
        with col_jump:
            if st.button("🧬 Open in 5-Cloud Viewer", width="stretch"):
                st.session_state["selected_sample_id"] = selected_sid
                st.session_state["lcv_ligand_select"] = selected_sid
                st.switch_page(str(Path(__file__).resolve().parent / "ligand_cloud_viewer.py"))

        aligned, loaded_clouds, shape_xyz = _load_aligned_clouds(catalog, selected_sid, show_hydrogens)

        avail_models = xai.models_for_sample(selected_sid)
        avail_datasets = xai.datasets_for_sample(selected_sid)
        if not avail_models or not avail_datasets:
            st.warning(f"No XAI stores contain `{selected_sid}`.")
            return

        # Per-layout selectors
        panel_specs: list[tuple[str, str, str, str]] = []  # (model, dataset, method, target_kind)
        c1, c2, c3, c4 = st.columns(4)

        if comp_mode == "Compare 4 Methods":
            sel_model = c1.selectbox(
                "Model", avail_models, format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m), key="xai_c1_m"
            )
            ds_for_m = xai.datasets_for_sample(selected_sid, model=sel_model)
            sel_ds = c2.selectbox("Dataset", ds_for_m, index=len(ds_for_m) - 1, key="xai_c1_d")
            avail_t = xai.available_targets(sel_model, sel_ds, selected_sid)
            sel_target = c3.radio(
                "Target",
                avail_t,
                horizontal=True,
                format_func=lambda t: "Predicted" if t == "pred" else "True class",
                key="xai_c1_t",
            )
            include_density = c4.checkbox("Include Density ref", value=False, key="xai_c1_dens")
            for m_key in METHODS:
                panel_specs.append((sel_model, sel_ds, m_key, sel_target))

        elif comp_mode == "Compare Models":
            sel_ds = c1.selectbox("Dataset", avail_datasets, index=len(avail_datasets) - 1, key="xai_c2_d")
            sel_method = c2.selectbox(
                "XAI Method", list(METHODS), format_func=lambda m: METHOD_LABELS[m], key="xai_c2_meth"
            )
            m_for_ds = xai.models_for_sample(selected_sid, dataset=sel_ds)
            has_true = any("true" in xai.available_targets(m, sel_ds, selected_sid) for m in m_for_ds)
            sel_target = c3.radio(
                "Target",
                ["pred", "true"] if has_true else ["pred"],
                horizontal=True,
                format_func=lambda t: "Predicted" if t == "pred" else "True (if wrong)",
                key="xai_c2_t",
            )
            include_density = c4.checkbox("Include Density ref", value=True, key="xai_c2_dens")
            for m_name in m_for_ds:
                t_eff = sel_target if sel_target in xai.available_targets(m_name, sel_ds, selected_sid) else "pred"
                panel_specs.append((m_name, sel_ds, sel_method, t_eff))

        elif comp_mode == "Compare Datasets (TU / TP / UP)":
            sel_model = c1.selectbox(
                "Model", avail_models, format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m), key="xai_c3_m"
            )
            sel_method = c2.selectbox(
                "XAI Method", list(METHODS), format_func=lambda m: METHOD_LABELS[m], key="xai_c3_meth"
            )
            ds_for_m = xai.datasets_for_sample(selected_sid, model=sel_model)
            has_true = any("true" in xai.available_targets(sel_model, d, selected_sid) for d in ds_for_m)
            sel_target = c3.radio(
                "Target",
                ["pred", "true"] if has_true else ["pred"],
                horizontal=True,
                format_func=lambda t: "Predicted" if t == "pred" else "True (if wrong)",
                key="xai_c3_t",
            )
            include_density = False
            for d_code in ds_for_m:
                t_eff = sel_target if sel_target in xai.available_targets(sel_model, d_code, selected_sid) else "pred"
                panel_specs.append((sel_model, d_code, sel_method, t_eff))

        else:  # Predicted vs. True (Misclassified)
            sel_model = c1.selectbox(
                "Model", avail_models, format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m), key="xai_c4_m"
            )
            ds_for_m = xai.datasets_for_sample(selected_sid, model=sel_model)
            # Prefer a dataset where this model actually misclassified the sample
            mis_ds = [d for d in ds_for_m if "true" in xai.available_targets(sel_model, d, selected_sid)]
            def_idx = ds_for_m.index(mis_ds[0]) if mis_ds else 0
            sel_ds = c2.selectbox("Dataset", ds_for_m, index=def_idx, key="xai_c4_d")
            sel_method = c3.selectbox(
                "XAI Method", list(METHODS), format_func=lambda m: METHOD_LABELS[m], key="xai_c4_meth"
            )
            include_density = c4.checkbox("Include Density ref", value=True, key="xai_c4_dens")
            avail_t = xai.available_targets(sel_model, sel_ds, selected_sid)
            if "true" not in avail_t:
                st.info(
                    f"`{MODEL_DISPLAY_NAMES.get(sel_model, sel_model)}` classified `{selected_sid}` **correctly** on `{sel_ds}` "
                    "(showing Predicted attribution only; switch Model/Dataset or filter to Misclassified ligands)."
                )
                panel_specs.append((sel_model, sel_ds, sel_method, "pred"))
            else:
                panel_specs.append((sel_model, sel_ds, sel_method, "pred"))
                panel_specs.append((sel_model, sel_ds, sel_method, "true"))

        # Assemble synchronized Three.js panels
        clouds_out: list[CloudData | None] = []
        titles_out: list[str | None] = []
        subs_out: list[str | None] = []
        cmodes_out: list[str | None] = []
        cmaps_out: list[str | None] = []
        scales_out: list[float | None] = []

        curves_for_plot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        diag_rows: list[dict[str, Any]] = []

        if include_density and panel_specs:
            ref_ds = panel_specs[0][1]
            ref_ckey = DATASET_TO_CLOUD_KEY[ref_ds]
            if ref_ckey in loaded_clouds:
                rc = loaded_clouds[ref_ckey]
                clouds_out.append(rc)
                titles_out.append(f"Input Density ({ref_ds})")
                subs_out.append(f"{rc.displayed_count:,} pts · density [{rc.vmin:.2f}, {rc.vmax:.2f}]")
                cmodes_out.append("density")
                cmaps_out.append("ice")
                scales_out.append(None)

        for m_name, ds_code, meth_key, t_kind in panel_specs:
            ckey = DATASET_TO_CLOUD_KEY[ds_code]
            base_cloud = loaded_clouds.get(ckey)
            scores = xai.get_scores(m_name, ds_code, selected_sid, meth_key, t_kind)
            mrow = xai.get_metric_row(m_name, ds_code, selected_sid, meth_key, t_kind)
            crv = xai.get_curves(m_name, ds_code, selected_sid, meth_key, t_kind)
            if base_cloud is None or scores is None or len(scores) != base_cloud.displayed_count:
                continue

            signed_c, s_scale = to_signed_cloud(base_cloud, scores, clip_pct=clip_pct)
            clouds_out.append(signed_c)
            m_lbl = MODEL_DISPLAY_NAMES.get(m_name, m_name)
            meth_lbl = METHOD_LABELS[meth_key]
            t_cls = mrow["target_class"] if mrow else ""
            if comp_mode == "Compare 4 Methods":
                p_title = meth_lbl
                c_lbl = meth_lbl
            elif comp_mode == "Compare Models":
                p_title = f"{m_lbl} ({ds_code})"
                c_lbl = m_lbl
            elif comp_mode == "Compare Datasets (TU / TP / UP)":
                p_title = f"{ds_code} — {m_lbl}"
                c_lbl = ds_code
            else:
                role = "Predicted" if t_kind == "pred" else "True Class"
                p_title = f"{role}: {t_cls} ({meth_lbl})"
                c_lbl = f"{role}: {t_cls}"

            titles_out.append(p_title)
            if mrow is not None:
                ok_s = "✓" if not mrow.get("is_misclassified") else "✗"
                subs_out.append(
                    f"{ok_s} Pred {mrow['pred_class']} ({float(mrow['pred_prob'])*100:.0f}%) · "
                    f"Target {t_cls} · Ins−Del {float(mrow['ins_del_gap']):+.2f}"
                )
                diag_rows.append(
                    {
                        "Panel": p_title,
                        "Model": m_lbl,
                        "Dataset": ds_code,
                        "Method": meth_lbl,
                        "Target": f"{t_cls} ({t_kind})",
                        "Pred (Prob)": f"{'✓' if not mrow['is_misclassified'] else '✗'} {mrow['pred_class']} ({float(mrow['pred_prob'])*100:.1f}%)",
                        "Base Margin": round(float(mrow["baseline_margin"]), 3),
                        "Ins AUC": round(float(mrow["insertion_auc"]), 3),
                        "Del AUC": round(float(mrow["deletion_auc"]), 3),
                        "Ins−Del Gap": round(float(mrow["ins_del_gap"]), 3),
                        "Surrogate R²": (
                            round(float(mrow["surrogate_r2"]), 3)
                            if pd.notna(mrow.get("surrogate_r2")) and str(mrow.get("surrogate_r2")) != ""
                            else None
                        ),
                        "Small": bool(mrow["is_small_cloud"]),
                        "Flat": bool(mrow["is_flat_attribution"]),
                        "Default-Pred": bool(mrow["is_default_prediction"]),
                    }
                )
            else:
                subs_out.append(None)

            cmodes_out.append("diverging")
            cmaps_out.append(cmap_key)
            scales_out.append(s_scale)
            if crv is not None:
                curves_for_plot[c_lbl] = crv

        if not clouds_out:
            st.warning("No matching XAI attribution panels could be assembled for this selection.")
        else:
            viewer_opts: dict[str, Any] = {
                "layout": "strip" if len(clouds_out) <= 3 else "grid",
                "theme": theme,
                "chem_rep": "ball_and_stick",
                "carbon_color": "slate",
                "show_molecule": show_molecule,
                "show_labels": False,
                "show_hydrogens": show_hydrogens,
                "show_box": False,
                "cloud_mode": cloud_mode,
                "colormap": "ice",
                "cloud_opacity": cloud_opacity,
                "density_alpha": True,
                "xai_importance_alpha": imp_alpha,
                "alpha_boost": 0.0,
                "point_size": point_size,
                "sphere_radius": 0.14,
                "presentation_mode": True,
            }
            html = build_viewer_html(
                aligned=aligned,
                clouds=clouds_out,
                shape_xyz=shape_xyz,
                options=viewer_opts,
                height=viewer_height,
                export_filename=f"{selected_sid}_xai_{comp_mode.lower().replace(' ', '_')}",
                panel_titles=titles_out,
                panel_subtitles=subs_out,
                panel_color_modes=cmodes_out,
                panel_colormaps=cmaps_out,
                panel_signed_scales=scales_out,
            )
            components.html(html, height=viewer_height + 10)

        # Diagnostic chips for primary panel + Faithfulness table + Ins/Del curve plot
        if panel_specs:
            p0 = panel_specs[0]
            m0 = xai.get_metric_row(p0[0], p0[1], selected_sid, p0[2], p0[3])
            if m0 is not None:
                st.markdown(format_flag_chips(m0), unsafe_allow_html=True)

        if curves_for_plot:
            fig = build_ins_del_figure(
                curves_for_plot,
                title=f"Deletion & Insertion Faithfulness Curves — {selected_sid}",
                height=330,
            )
            st.plotly_chart(fig, use_container_width=True)

        if diag_rows:
            st.markdown("#### Faithfulness & Diagnostic Metrics")
            st.dataframe(pd.DataFrame(diag_rows), hide_index=True, width="stretch")

    # ------------------------------------------------------------------
    # Tab 2: Dataset-Wide Faithfulness Benchmark Summary
    # ------------------------------------------------------------------
    with tab_bench:
        if all_df.empty:
            st.info("No faithfulness metrics available yet.")
            return

        b1, b2 = st.columns([1.2, 2.8])
        target_filter = b1.radio(
            "Target rows",
            ["pred", "true", "all"],
            horizontal=True,
            format_func=lambda t: {"pred": "Predicted class", "true": "True (misclassified)", "all": "All rows"}[t],
            key="xai_bench_t",
        )
        sub = all_df if target_filter == "all" else all_df[all_df["target_kind"] == target_filter]
        if sub.empty:
            st.info("No rows match the selected target filter.")
            return

        grp = (
            sub.groupby(["model", "dataset", "objective", "method"], as_index=False)
            .agg(
                Samples=("sample_id", "nunique"),
                Mean_Ins_AUC=("insertion_auc", "mean"),
                Mean_Del_AUC=("deletion_auc", "mean"),
                Mean_Ins_Del_Gap=("ins_del_gap", "mean"),
                Mean_Norm_Ins=("norm_insertion_auc", "mean"),
                Mean_Norm_Del=("norm_deletion_auc", "mean"),
                Mean_R2=("surrogate_r2", "mean"),
                Small_Pct=("is_small_cloud", lambda s: 100.0 * s.mean()),
                Flat_Pct=("is_flat_attribution", lambda s: 100.0 * s.mean()),
                Default_Pred_Pct=("is_default_prediction", lambda s: 100.0 * s.mean()),
                CSV_Mismatches=("eval_mismatch", "sum"),
            )
        )
        grp["Model"] = grp["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
        grp["Method"] = grp["method"].map(lambda m: METHOD_LABELS.get(m, m))

        display_cols = [
            "Model",
            "dataset",
            "objective",
            "Method",
            "Samples",
            "Mean_Ins_AUC",
            "Mean_Del_AUC",
            "Mean_Ins_Del_Gap",
            "Mean_Norm_Ins",
            "Mean_Norm_Del",
            "Mean_R2",
            "Small_Pct",
            "Flat_Pct",
            "Default_Pred_Pct",
            "CSV_Mismatches",
        ]
        st.dataframe(
            grp[display_cols].rename(
                columns={
                    "dataset": "Dataset",
                    "objective": "Objective",
                    "Mean_Ins_AUC": "Ins AUC (↑)",
                    "Mean_Del_AUC": "Del AUC (↓)",
                    "Mean_Ins_Del_Gap": "Ins−Del Gap (↑)",
                    "Mean_Norm_Ins": "Norm Ins (↑)",
                    "Mean_Norm_Del": "Norm Del (↓)",
                    "Mean_R2": "Surrogate R²",
                    "Small_Pct": "Small %",
                    "Flat_Pct": "Flat %",
                    "Default_Pred_Pct": "Default-Pred %",
                    "CSV_Mismatches": "CSV Mismatches",
                }
            ),
            hide_index=True,
            width="stretch",
        )

        # Grouped bar chart of Ins-Del Gap across models, datasets, and methods
        grp["Run"] = grp["Model"] + " (" + grp["dataset"] + ")"
        bar_fig = px.bar(
            grp,
            x="Run",
            y="Mean_Ins_Del_Gap",
            color="Method",
            barmode="group",
            title="Mean Faithfulness Gap (Insertion AUC − Deletion AUC; higher = more faithful)",
            labels={"Mean_Ins_Del_Gap": "Mean (Insertion − Deletion) Logit Margin AUC"},
            height=380,
        )
        st.plotly_chart(bar_fig, use_container_width=True)


render_page()
