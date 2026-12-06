"""Spherical Occlusion / Point Dropping: local 3D radius masking with Gaussian aggregation."""

from __future__ import annotations

import numpy as np

from src.xai.adapters.base import ModelAdapter
from src.xai.superpoints import farthest_point_sampling
from src.xai.targets import logit_margin, min_keep_points
from src.xai.types import BaselinePrediction, MethodAttribution, PointCloudSample, XaiConfig


def explain_spherical_occlusion(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    baseline: BaselinePrediction,
    targets: list[tuple[str, int]],
    cfg: XaiConfig,
) -> dict[str, MethodAttribution]:
    """Slide local 3D occlusion spheres over FPS probe centers and scatter signed margin drops."""
    n = sample.n_points
    if n == 0:
        return {
            tk: MethodAttribution("occlusion", tk, c_idx, np.empty(0, dtype=np.float32), 0.0)
            for tk, c_idx in targets
        }

    pts = sample.coords_angstrom.astype(np.float64)
    n_centers = min(cfg.n_occlusion_centers, n)
    center_idx = farthest_point_sampling(pts, n_centers)
    centers = pts[center_idx]  # (K_c, 3)

    # Pairwise Euclidean distance (N, K_c)
    diff = pts[:, None, :] - centers[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    min_keep = min_keep_points(n)
    max_drop = max(1, min(n - min_keep, int(round(cfg.occlusion_max_drop_frac * n))))

    # Build probe masks across configured radii (adaptively shrunk on tiny clouds)
    probe_masks: list[np.ndarray] = []
    probe_weights: list[np.ndarray] = []

    span = float(np.max(np.ptp(pts, axis=0))) if n > 1 else 1.0
    radii = list(cfg.occlusion_radii_ang)
    if span < 3.0:
        radii = [min(r, max(0.4, span * (0.25 + 0.15 * idx))) for idx, r in enumerate(radii)]

    for r in radii:
        sigma = max(0.35, 0.6 * r)
        for c_i in range(n_centers):
            d_col = dist[:, c_i]
            occluded = d_col <= r
            n_occ = int(occluded.sum())
            if n_occ == 0:
                occluded[center_idx[c_i]] = True
                n_occ = 1
            elif n_occ > max_drop:
                # Keep only the nearest max_drop points inside the sphere
                nearest = np.argpartition(d_col, max_drop - 1)[:max_drop]
                occluded = np.zeros(n, dtype=bool)
                occluded[nearest] = True

            keep_mask = ~occluded
            w = np.zeros(n, dtype=np.float64)
            w[occluded] = np.exp(-0.5 * (d_col[occluded] / sigma) ** 2)
            probe_masks.append(keep_mask)
            probe_weights.append(w)

    # Deduplicate identical binary masks so we never run redundant forward passes
    mask_bytes_to_uid: dict[bytes, int] = {}
    unique_masks: list[np.ndarray] = []
    probe_to_uid = np.empty(len(probe_masks), dtype=np.int32)
    for idx, m in enumerate(probe_masks):
        key = np.packbits(m).tobytes()
        uid = mask_bytes_to_uid.get(key)
        if uid is None:
            uid = len(unique_masks)
            mask_bytes_to_uid[key] = uid
            unique_masks.append(m)
        probe_to_uid[idx] = uid

    unique_arr = np.asarray(unique_masks, dtype=bool)
    unique_logits = adapter.predict_masked_batch(sample, unique_arr, batch_size=cfg.batch_size)

    w_mat = np.asarray(probe_weights, dtype=np.float64)  # (P, N)
    w_sum = np.sum(w_mat, axis=0)  # (N,)

    results: dict[str, MethodAttribution] = {}
    for target_kind, class_idx in targets:
        base_m = float(logit_margin(baseline.logits, class_idx))
        unique_m = logit_margin(unique_logits, class_idx).astype(np.float64)
        probe_m = unique_m[probe_to_uid]
        # Signed drop: positive when occluding region lowers target margin -> region supports target
        deltas = base_m - probe_m  # (P,)
        scores = np.where(w_sum > 1e-12, (w_mat.T @ deltas) / np.maximum(w_sum, 1e-12), 0.0).astype(
            np.float32
        )
        pert_range = float(np.max(probe_m) - np.min(probe_m)) if len(probe_m) else 0.0
        results[target_kind] = MethodAttribution(
            method="occlusion",
            target_kind=target_kind,
            target_class_idx=class_idx,
            scores=scores,
            pert_margin_range=pert_range,
            extra={"n_unique_masks": int(len(unique_masks))},
        )
    return results
