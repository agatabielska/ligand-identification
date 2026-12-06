"""3D RISE / OccAM: randomly rotated & shifted multi-scale 3D voxel-grid masking."""

from __future__ import annotations

import numpy as np

from src.xai.adapters.base import ModelAdapter
from src.xai.targets import adaptive_keep_prob, enforce_min_keep, logit_margin, min_keep_points
from src.xai.types import MethodAttribution, PointCloudSample, XaiConfig


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniformly distributed proper 3D rotation matrix R in SO(3)."""
    a = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d[None, :]
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float32)


def generate_rise_occam_masks(
    coords_angstrom: np.ndarray,
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate ``(M, N)`` boolean masks via randomly rotated & shifted 3D voxel grids."""
    n = coords_angstrom.shape[0]
    m = cfg.n_rise
    if n == 0:
        return np.zeros((m, 0), dtype=bool)

    pts = coords_angstrom.astype(np.float32)
    center = pts.mean(axis=0, keepdims=True)
    centered = pts - center
    span = float(np.max(np.ptp(centered, axis=0))) if n > 1 else 1.0
    span = max(span, 0.5)

    cell_min = min(cfg.rise_cell_min_ang, max(0.35, span * 0.22))
    cell_max = min(cfg.rise_cell_max_ang, max(cell_min * 1.4, span * 0.48))

    p_keep = adaptive_keep_prob(n, cfg)
    min_keep = min_keep_points(n)

    masks = np.empty((m, n), dtype=bool)
    for i in range(m):
        rot = _random_so3(rng)
        cell = float(rng.uniform(cell_min, cell_max))
        shift = rng.uniform(0.0, cell, size=(1, 3)).astype(np.float32)

        rotated = centered @ rot.T
        vox = np.floor((rotated + shift) / cell).astype(np.int32)
        # Compact unique voxel IDs via lexicographical hash/unique
        _, inv = np.unique(vox, axis=0, return_inverse=True)
        n_cells = int(inv.max()) + 1
        cell_keep = rng.random(n_cells) < p_keep
        if not np.any(cell_keep):
            cell_keep[int(rng.integers(0, n_cells))] = True
        if np.all(cell_keep) and n_cells > 1:
            cell_keep[int(rng.integers(0, n_cells))] = False

        mask = cell_keep[inv]
        masks[i] = enforce_min_keep(mask, min_keep, rng)

    return masks


def explain_rise_occam(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    targets: list[tuple[str, int]],
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> dict[str, MethodAttribution]:
    """Compute signed 3D RISE/OccAM attributions for all requested targets in one batch."""
    n = sample.n_points
    if n == 0:
        return {
            tk: MethodAttribution("rise", tk, c_idx, np.empty(0, dtype=np.float32), 0.0)
            for tk, c_idx in targets
        }

    masks = generate_rise_occam_masks(sample.coords_angstrom, cfg, rng)  # (M, N)
    logits = adapter.predict_masked_batch(sample, masks, batch_size=cfg.batch_size)  # (M, C)

    b = masks.astype(np.float64)
    b_centered = b - b.mean(axis=0, keepdims=True)
    denom = np.sum(b_centered * b_centered, axis=0)  # (N,)

    results: dict[str, MethodAttribution] = {}
    for target_kind, class_idx in targets:
        s = logit_margin(logits, class_idx).astype(np.float64)
        s_centered = s - s.mean()
        # Exact centered marginal effect: E[s | b_i=1] - E[s | b_i=0]
        numer = b_centered.T @ s_centered
        scores = np.where(denom > 1e-8, numer / np.maximum(denom, 1e-8), 0.0).astype(np.float32)
        pert_range = float(np.max(s) - np.min(s)) if len(s) else 0.0
        results[target_kind] = MethodAttribution(
            method="rise",
            target_kind=target_kind,
            target_class_idx=class_idx,
            scores=scores,
            pert_margin_range=pert_range,
        )
    return results
