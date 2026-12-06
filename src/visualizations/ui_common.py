"""Shared Streamlit cached loaders and HTML hover-tooltip UI helpers for visualization pages."""

from __future__ import annotations

import html as html_lib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from src.visualizations.chemistry import (
    AlignedLigand,
    RigidCoOrientation,
    align_ligand_to_density,
    fetch_ccd_ideal_structure,
    fetch_ligand_2d_svg,
    fetch_ligand_structure,
    get_element_info,
    resolve_mismatched_cloud_alignment,
)
from src.visualizations.data_index import (
    CloudData,
    DatasetCatalog,
    build_or_load_catalog,
    load_cloud,
    load_dense_zyx,
)
from src.visualizations.predictions_index import (
    PredictionsCatalog,
    load_predictions_catalog,
)
from src.visualizations.xai_index import (
    XaiCatalog,
    load_xai_catalog,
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


@st.cache_resource(show_spinner="Indexing 5 point-cloud datasets...")
def get_dataset_catalog() -> DatasetCatalog:
    return build_or_load_catalog()


@st.cache_resource(show_spinner="Loading model prediction CSVs (min_val_loss)...")
def get_predictions_catalog(_schema_version: int = 3) -> PredictionsCatalog:
    return load_predictions_catalog(objective_filter="min_val_loss")


@st.cache_resource(show_spinner="Loading precomputed XAI maps...")
def get_xai_catalog(_schema_version: int = 1) -> XaiCatalog:
    return load_xai_catalog()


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


def hover_span(inner_html: str, tooltip: str) -> str:
    safe_tip = html_lib.escape(tooltip, quote=True)
    return (
        f'<span title="{safe_tip}" '
        f'style="cursor:help;border-bottom:1px dotted rgba(100,116,139,0.65);padding-bottom:1px;">'
        f"{inner_html}</span>"
    )


def hover_stat_line(label: str, value_html: str, tooltip: str) -> str:
    return (
        f'<div style="margin:3px 0;font-size:0.92rem;">'
        f'{hover_span(f"<b>{html_lib.escape(label)}:</b>", tooltip)} {value_html}</div>'
    )


def element_legend_html(aligned: AlignedLigand, carbon_color: str, show_hydrogens: bool) -> str:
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
        f'{hover_span("Elements in this molecule (hover any atom in 3D or chip below)", "Color key for the 3D chemical structure. Atomic weight is given in Daltons (Da = g/mol).")}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{"".join(chips)}</div>'
        "</div>"
    )


def mol_stats_row(
    role: str,
    aligned: AlignedLigand,
    cloud_fit_label: str,
    similarity_label: str | None = None,
) -> dict[str, Any]:
    s = aligned.structure
    m = s.metadata
    heavy = [c for a, c in zip(s.atoms, aligned.coords_xyz) if a.element.upper() != "H"]
    span = float(max(np.ptp(np.array(heavy), axis=0))) if len(heavy) > 1 else 0.0
    row: dict[str, Any] = {
        "Role": role,
        "Code": s.comp_id,
        "Name": m.name,
        "Formula": m.formula or "—",
        "Weight (Da)": f"{m.formula_weight:.1f}" if m.formula_weight else "—",
        "Heavy Atoms": len(heavy),
        "Max Span (Å)": f"{span:.1f} Å",
        "Cloud Fit": cloud_fit_label,
    }
    if similarity_label is not None:
        row["3D Similarity"] = similarity_label
    return row


def compute_pca_extents_angstrom(coords_xyz: np.ndarray) -> tuple[float, float, float]:
    """Compute rotation/translation-invariant sorted 3D PCA principal extents (e1 <= e2 <= e3) in Å."""
    pts = np.asarray(coords_xyz, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 2:
        return (0.0, 0.0, 0.0)
    centered = pts - pts.mean(axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(len(pts) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    spans = np.sort(np.ptp(proj, axis=0))
    return (float(spans[0]), float(spans[1]), float(spans[2]))


def shape_similarity_pct(
    ext_a: tuple[float, float, float], ext_b: tuple[float, float, float]
) -> float:
    """Smooth 0–100% 3D shape & size similarity from sorted PCA extents."""
    va = np.asarray(ext_a, dtype=np.float64)
    vb = np.asarray(ext_b, dtype=np.float64)
    denom = max(float(np.linalg.norm(va)), float(np.linalg.norm(vb)), 1.0)
    dist = float(np.linalg.norm(va - vb))
    return float(100.0 * np.exp(-dist / denom))


def compute_structure_overlap_metrics(
    true_aligned: AlignedLigand,
    pred_aligned: AlignedLigand,
) -> tuple[float, float]:
    """Return ``(shape_sim_pct, chamfer_angstrom)`` between two aligned heavy-atom structures."""
    from scipy.spatial import cKDTree

    ha = np.array(
        [c for a, c in zip(true_aligned.structure.atoms, true_aligned.coords_xyz) if a.element.upper() != "H"],
        dtype=np.float64,
    )
    hb = np.array(
        [c for a, c in zip(pred_aligned.structure.atoms, pred_aligned.coords_xyz) if a.element.upper() != "H"],
        dtype=np.float64,
    )
    if len(ha) == 0 or len(hb) == 0:
        return 0.0, float("nan")
    sim = shape_similarity_pct(compute_pca_extents_angstrom(ha), compute_pca_extents_angstrom(hb))
    da, _ = cKDTree(hb).query(ha)
    db, _ = cKDTree(ha).query(hb)
    chamfer = 0.5 * (float(np.mean(da)) + float(np.mean(db)))
    return sim, chamfer


@st.cache_data(max_entries=128, show_spinner=False)
def _cached_class_exemplar_extents(
    comp_id: str,
    max_exemplars: int = 120,
) -> list[tuple[str, tuple[float, float, float], int]]:
    """Precompute and cache 3D PCA extents for up to ``max_exemplars`` real instances of ``comp_id``."""
    from src.visualizations.data_index import VOXEL_SIZE_ANGSTROM

    catalog = get_dataset_catalog()
    preds = get_predictions_catalog()
    code_u = comp_id.upper()
    test_sids = [
        sid
        for sid in preds.sample_ids
        if sid in catalog.entries and catalog.entries[sid]["comp_id"].upper() == code_u
    ]
    test_set = set(test_sids)
    other_sids = [
        sid
        for sid in catalog.sample_ids
        if sid not in test_set and catalog.entries[sid]["comp_id"].upper() == code_u
    ]
    pool = (test_sids + other_sids)[:max_exemplars]

    out: list[tuple[str, tuple[float, float, float], int]] = []
    for sid in pool:
        p = (
            catalog.resolve_path(sid, "thresholded_uniform")
            or catalog.resolve_path(sid, "thresholded_probabilistic")
            or catalog.resolve_path(sid, "unthresholded_probabilistic")
        )
        if p is None or not p.exists():
            continue
        try:
            with np.load(p) as z:
                if "indices" in z:
                    idx = z["indices"]
                    vals = z["values"]
                    idx = idx[vals > 0]
                    coords = idx[:, [2, 1, 0]].astype(np.float32) * np.float32(VOXEL_SIZE_ANGSTROM)
                else:
                    arr = z[z.files[0]]
                    idx = np.argwhere(arr > 0)
                    coords = idx[:, [2, 1, 0]].astype(np.float32) * np.float32(VOXEL_SIZE_ANGSTROM)
            ext = compute_pca_extents_angstrom(coords)
            out.append((sid, ext, int(len(coords))))
        except Exception:
            continue
    return out


def rank_class_exemplars_by_similarity(
    ref_coords_xyz: np.ndarray,
    comp_id: str,
    exclude_sid: str | None = None,
    max_exemplars: int = 120,
) -> list[dict[str, Any]]:
    """Rank real dataset instances of ``comp_id`` by 3D PCA shape similarity to ``ref_coords_xyz``."""
    ref_ext = compute_pca_extents_angstrom(ref_coords_xyz)
    descs = _cached_class_exemplar_extents(comp_id, max_exemplars=max_exemplars)
    ranked: list[dict[str, Any]] = []
    for sid, ext, n_pts in descs:
        if exclude_sid and sid == exclude_sid:
            continue
        sim = shape_similarity_pct(ref_ext, ext)
        ranked.append(
            {
                "sample_id": sid,
                "sim_pct": sim,
                "extents": ext,
                "n_pts": n_pts,
                "label": f"{sid} — {sim:.0f}% 3D shape sim ({ext[2]:.1f}×{ext[1]:.1f}×{ext[0]:.1f} Å)",
            }
        )
    ranked.sort(key=lambda d: (-d["sim_pct"], d["sample_id"]))
    return ranked
