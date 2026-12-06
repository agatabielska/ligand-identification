"""Cached loader and signed-colormap preparation for precomputed 3D XAI maps."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.visualizations.data_index import CloudData
from src.xai import DATASET_TO_CLOUD_KEY, DATASETS, METHOD_LABELS, METHODS, MODEL_DISPLAY_NAMES, MODELS
from src.xai.storage import XaiStoreReader

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XAI_DIR = REPO_ROOT / "xai_maps"
XAI_DIR_ENV = "LIGAND_VIZ_XAI_DIR"

DIVERGING_CMAPS: dict[str, str] = {
    "Blue–White–Red (BWR)": "bwr",
    "Red–Blue (Colorblind-safe)": "rdbu_r",
    "Purple–White–Green (PiYG)": "piyg",
}


def resolve_xai_dir(override: Path | str | None = None) -> Path:
    if override:
        return Path(override)
    env = os.environ.get(XAI_DIR_ENV)
    if env:
        return Path(env)
    return DEFAULT_XAI_DIR


class XaiCatalog:
    """In-memory index over all precomputed ``xai_maps/<model>_<dataset>/`` memmap stores."""

    def __init__(self, root_dir: Path, stores: dict[tuple[str, str], XaiStoreReader]) -> None:
        self.root_dir = root_dir
        self.stores = stores  # (model, dataset) -> XaiStoreReader

        model_order = {m: i for i, m in enumerate(MODELS)}
        ds_order = {d: i for i, d in enumerate(DATASETS)}
        self.available_models: list[str] = sorted(
            {m for m, _ in stores}, key=lambda m: (model_order.get(m, 99), m)
        )
        self.available_datasets: list[str] = sorted(
            {d for _, d in stores}, key=lambda d: (ds_order.get(d, 99), d)
        )

        all_sids: set[str] = set()
        for reader in stores.values():
            all_sids.update(reader.sample_ids)
        self.sample_ids: list[str] = sorted(all_sids)
        self.sample_id_set: set[str] = all_sids

    @property
    def has_data(self) -> bool:
        return bool(self.stores) and bool(self.sample_ids)

    def get_store(self, model: str, dataset: str) -> XaiStoreReader | None:
        return self.stores.get((model, dataset))

    def models_for_sample(self, sample_id: str, dataset: str | None = None) -> list[str]:
        out = []
        for m in self.available_models:
            if dataset is not None:
                st = self.stores.get((m, dataset))
                if st is not None and st.has_sample(sample_id):
                    out.append(m)
            else:
                if any(
                    (st := self.stores.get((m, d))) is not None and st.has_sample(sample_id)
                    for d in self.available_datasets
                ):
                    out.append(m)
        return out

    def datasets_for_sample(self, sample_id: str, model: str | None = None) -> list[str]:
        out = []
        for d in self.available_datasets:
            if model is not None:
                st = self.stores.get((model, d))
                if st is not None and st.has_sample(sample_id):
                    out.append(d)
            else:
                if any(
                    (st := self.stores.get((m, d))) is not None and st.has_sample(sample_id)
                    for m in self.available_models
                ):
                    out.append(d)
        return out

    def available_targets(self, model: str, dataset: str, sample_id: str) -> list[str]:
        st = self.stores.get((model, dataset))
        return st.available_targets(sample_id) if st is not None else []

    def get_scores(
        self,
        model: str,
        dataset: str,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> np.ndarray | None:
        st = self.stores.get((model, dataset))
        return st.get_scores(sample_id, method, target_kind) if st is not None else None

    def get_curves(
        self,
        model: str,
        dataset: str,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> tuple[np.ndarray, np.ndarray] | None:
        st = self.stores.get((model, dataset))
        return st.get_curves(sample_id, method, target_kind) if st is not None else None

    def get_metric_row(
        self,
        model: str,
        dataset: str,
        sample_id: str,
        method: str,
        target_kind: str = "pred",
    ) -> dict[str, Any] | None:
        st = self.stores.get((model, dataset))
        return st.get_metric_row(sample_id, method, target_kind) if st is not None else None

    def all_metrics_df(self) -> pd.DataFrame:
        dfs = [st.metrics_df for st in self.stores.values() if not st.metrics_df.empty]
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)


def load_xai_catalog(xai_dir: Path | str | None = None) -> XaiCatalog:
    root = resolve_xai_dir(xai_dir)
    stores: dict[tuple[str, str], XaiStoreReader] = {}
    if root.is_dir():
        for sub in sorted(root.iterdir()):
            if not sub.is_dir() or not (sub / "manifest.json").is_file():
                continue
            try:
                reader = XaiStoreReader(sub)
                stores[(reader.model, reader.dataset)] = reader
            except Exception:
                continue
    return XaiCatalog(root_dir=root, stores=stores)


def to_signed_cloud(
    cloud: CloudData,
    scores: np.ndarray,
    clip_pct: float = 98.0,
    label_override: str | None = None,
) -> tuple[CloudData, float]:
    """Attach symmetrically normalized signed XAI scores to a CloudData (0.0 -> 0.5 midpoint)."""
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) != cloud.displayed_count:
        raise ValueError(
            f"XAI attribution length ({len(arr)}) does not match displayed cloud points ({cloud.displayed_count})"
        )
    if len(arr) == 0:
        return cloud, 1.0

    abs_vals = np.abs(arr)
    pct = float(np.clip(clip_pct, 50.0, 100.0))
    scale = float(np.percentile(abs_vals, pct))
    if not np.isfinite(scale) or scale < 1e-8:
        max_abs = float(np.max(abs_vals))
        scale = max_abs if max_abs >= 1e-8 else 1.0

    signed_unit = np.clip(arr / scale, -1.0, 1.0)
    values_norm = (signed_unit * 0.5 + 0.5).astype(np.float32)

    signed_cloud = CloudData(
        key=cloud.key,
        label=label_override or cloud.label,
        coords_xyz=cloud.coords_xyz,
        values=arr,
        values_norm=values_norm,
        shape_zyx=cloud.shape_zyx,
        shape_xyz=cloud.shape_xyz,
        total_nonzero=cloud.total_nonzero,
        displayed_count=cloud.displayed_count,
        vmin=-scale,
        vmax=scale,
        is_sparse=cloud.is_sparse,
        density_sampled=False,
    )
    return signed_cloud, scale


def build_ins_del_figure(
    curves_by_label: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str = "Faithfulness: Deletion & Insertion Logit Margin Curves",
    height: int = 320,
) -> go.Figure:
    """Create side-by-side Deletion and Insertion curves (raw logit margins vs. point fraction)."""
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Deletion (lower AUC = better)", "Insertion (higher AUC = better)"),
        shared_yaxes=True,
        horizontal_spacing=0.08,
    )
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"]
    for idx, (lbl, (del_c, ins_c)) in enumerate(curves_by_label.items()):
        col = palette[idx % len(palette)]
        xs = np.linspace(0.0, 100.0, len(del_c))
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=del_c,
                mode="lines+markers",
                name=lbl,
                legendgroup=lbl,
                line=dict(color=col, width=2.2),
                marker=dict(size=4),
                hovertemplate="%{fullData.name}<br>Removed: %{x:.0f}%<br>Margin: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ins_c,
                mode="lines+markers",
                name=lbl,
                legendgroup=lbl,
                showlegend=False,
                line=dict(color=col, width=2.2),
                marker=dict(size=4),
                hovertemplate="%{fullData.name}<br>Inserted: %{x:.0f}%<br>Margin: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.add_hline(y=0.0, line_dash="dot", line_color="rgba(100,116,139,0.6)")
    fig.update_xaxes(title_text="% top-attributed points removed", row=1, col=1)
    fig.update_xaxes(title_text="% top-attributed points inserted", row=1, col=2)
    fig.update_yaxes(title_text="Raw Logit Margin (z_c - max_{j≠c} z_j)", row=1, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=height,
        margin=dict(l=55, r=20, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
    )
    return fig


def format_flag_chips(metric_row: dict[str, Any]) -> str:
    """Format compact HTML diagnostic badges for a faithfulness metric row."""
    chips: list[str] = []
    obj = str(metric_row.get("objective", ""))
    if obj == "val_acc":
        chips.append(
            '<span title="Computed on temporary accuracy-optimized checkpoint; will switch to min_val_loss once all checkpoints are ready." '
            'style="background:rgba(245,158,11,0.16);color:#b45309;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "checkpoint: val_acc (temp)</span>"
        )
    if metric_row.get("is_small_cloud"):
        chips.append(
            '<span title="Cloud has fewer than 500 points; adaptive keep-ratio and superpoint sizing were applied." '
            'style="background:rgba(59,130,246,0.14);color:#1d4ed8;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "Small cloud (&lt;500 pts · adaptive keep)</span>"
        )
    if metric_row.get("is_flat_attribution"):
        chips.append(
            '<span title="Perturbation logit margin variance or score std was near zero — model output was insensitive to local point perturbations." '
            'style="background:rgba(239,68,68,0.15);color:#b91c1c;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "⚠️ Flat attribution</span>"
        )
    if metric_row.get("is_default_prediction"):
        empty_cls = metric_row.get("empty_pred_class", "")
        chips.append(
            f'<span title="Empty/ultra-sparse cloud already predicts the target class ({empty_cls}) or deleting 90% of points retained >80% margin (possible prior/default-class bias)." '
            'style="background:rgba(239,68,68,0.15);color:#b91c1c;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "⚠️ Default-prediction flag</span>"
        )
    if metric_row.get("eval_mismatch"):
        chips.append(
            '<span title="Unperturbed checkpoint prediction differed from the reference CSV." '
            'style="background:rgba(239,68,68,0.2);color:#991b1b;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "⚠️ CSV mismatch</span>"
        )
    if not chips:
        chips.append(
            '<span style="background:rgba(34,197,94,0.15);color:#15803d;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;">'
            "✓ Diagnostics clean</span>"
        )
    return '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 6px 0;">' + "".join(chips) + "</div>"


def assemble_xai_comparison_panels(
    xai: XaiCatalog,
    loaded_clouds: dict[str, CloudData],
    sample_id: str,
    comp_mode: str,
    panel_specs: list[tuple[str, str, str, str]],
    cmap_key: str = "bwr",
    clip_pct: float = 98.0,
    include_density: bool = False,
) -> dict[str, Any]:
    """Assemble synchronized Three.js panel payloads, Ins/Del curves, and diagnostics table rows.

    Shared by both the main ``Ligand & 5-Cloud Viewer`` page and the dedicated ``XAI Explorer`` page.
    """
    clouds_out: list[CloudData | None] = []
    titles_out: list[str | None] = []
    subs_out: list[str | None] = []
    cmodes_out: list[str | None] = []
    cmaps_out: list[str | None] = []
    scales_out: list[float | None] = []
    curves_for_plot: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    diag_rows: list[dict[str, Any]] = []
    primary_metric_row: dict[str, Any] | None = None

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

    # Detect which dimensions vary across panel_specs so custom grid titles are concise & unambiguous
    n_u_models = len({p[0] for p in panel_specs})
    n_u_ds = len({p[1] for p in panel_specs})
    n_u_meth = len({p[2] for p in panel_specs})
    n_u_tgt = len({p[3] for p in panel_specs})

    for m_name, ds_code, meth_key, t_kind in panel_specs:
        ckey = DATASET_TO_CLOUD_KEY[ds_code]
        base_cloud = loaded_clouds.get(ckey)
        scores = xai.get_scores(m_name, ds_code, sample_id, meth_key, t_kind)
        mrow = xai.get_metric_row(m_name, ds_code, sample_id, meth_key, t_kind)
        crv = xai.get_curves(m_name, ds_code, sample_id, meth_key, t_kind)
        if base_cloud is None or scores is None or len(scores) != base_cloud.displayed_count:
            continue

        if primary_metric_row is None and mrow is not None:
            primary_metric_row = mrow

        signed_c, s_scale = to_signed_cloud(base_cloud, scores, clip_pct=clip_pct)
        clouds_out.append(signed_c)
        m_lbl = MODEL_DISPLAY_NAMES.get(m_name, m_name)
        meth_lbl = METHOD_LABELS[meth_key]
        t_cls = mrow["target_class"] if mrow else ""

        if "Custom" in comp_mode:
            parts = []
            if n_u_models > 1 or (n_u_ds == 1 and n_u_meth == 1):
                parts.append(m_lbl)
            if n_u_ds > 1 or n_u_models > 1:
                parts.append(ds_code)
            if n_u_meth > 1 or not parts:
                parts.append(meth_lbl)
            if n_u_tgt > 1:
                parts.append(f"{'Pred' if t_kind == 'pred' else 'True'}: {t_cls}")
            p_title = " · ".join(parts)
            c_lbl = p_title
        elif "4" in comp_mode and "Method" in comp_mode:
            p_title = meth_lbl
            c_lbl = meth_lbl
        elif "Model" in comp_mode:
            p_title = f"{m_lbl} ({ds_code})"
            c_lbl = m_lbl
        elif "Dataset" in comp_mode:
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

    return {
        "clouds": clouds_out,
        "titles": titles_out,
        "subtitles": subs_out,
        "color_modes": cmodes_out,
        "colormaps": cmaps_out,
        "scales": scales_out,
        "curves": curves_for_plot,
        "diag_rows": diag_rows,
        "primary_metric_row": primary_metric_row,
    }


__all__ = [
    "DEFAULT_XAI_DIR",
    "DIVERGING_CMAPS",
    "METHOD_LABELS",
    "METHODS",
    "MODEL_DISPLAY_NAMES",
    "XaiCatalog",
    "assemble_xai_comparison_panels",
    "build_ins_del_figure",
    "format_flag_chips",
    "load_xai_catalog",
    "resolve_xai_dir",
    "to_signed_cloud",
]
