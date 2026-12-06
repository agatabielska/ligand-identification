"""Cached loader and signed-colormap preparation for precomputed 3D XAI maps."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.visualizations.data_index import CloudData
from src.xai import DATASETS, METHOD_LABELS, METHODS, MODEL_DISPLAY_NAMES, MODELS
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


__all__ = [
    "DEFAULT_XAI_DIR",
    "DIVERGING_CMAPS",
    "METHOD_LABELS",
    "METHODS",
    "MODEL_DISPLAY_NAMES",
    "XaiCatalog",
    "build_ins_del_figure",
    "format_flag_chips",
    "load_xai_catalog",
    "resolve_xai_dir",
    "to_signed_cloud",
]
