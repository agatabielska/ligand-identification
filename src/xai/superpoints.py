"""Deterministic 3D superpoint segmentation for PointLIME and PointKernelSHAP."""

from __future__ import annotations

import numpy as np


def farthest_point_sampling(coords: np.ndarray, k: int) -> np.ndarray:
    """Deterministic FPS starting from the point farthest from the cloud centroid.

    Args:
        coords: ``(N, 3)`` float32/float64 coordinates.
        k: Number of centers to select (``1 <= k <= N``).

    Returns:
        ``(k,)`` int64 indices of selected center points.
    """
    n = coords.shape[0]
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int64)
    k = min(k, n)
    pts = np.asarray(coords, dtype=np.float64)
    centroid = pts.mean(axis=0, keepdims=True)
    d_cent = np.sum((pts - centroid) ** 2, axis=1)

    selected = np.empty(k, dtype=np.int64)
    selected[0] = int(np.argmax(d_cent))
    min_dist_sq = np.sum((pts - pts[selected[0]]) ** 2, axis=1)
    min_dist_sq[selected[0]] = -1.0

    for i in range(1, k):
        nxt = int(np.argmax(min_dist_sq))
        selected[i] = nxt
        dist_sq = np.sum((pts - pts[nxt]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
        min_dist_sq[nxt] = -1.0

    return selected


def segment_superpoints(
    coords_angstrom: np.ndarray,
    k_min: int = 8,
    k_max: int = 20,
    target_pts_per_sp: int = 125,
    n_lloyd_iters: int = 5,
) -> tuple[np.ndarray, int]:
    """Partition a 3D point cloud into spatially coherent deterministic superpoints.

    Uses adaptive superpoint count ``K(N)``, deterministic FPS initialization,
    and Lloyd k-means refinement in physical Angstrom space.

    Returns:
        ``(labels, k)`` where ``labels`` has shape ``(N,)`` with contiguous IDs in ``0..k-1``.
    """
    n = coords_angstrom.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    if n <= 2:
        return np.arange(n, dtype=np.int32), n

    k_est = int(round(n / max(1, target_pts_per_sp)))
    k = int(np.clip(k_est, min(k_min, n), min(k_max, n)))

    pts = np.asarray(coords_angstrom, dtype=np.float64)
    init_idx = farthest_point_sampling(pts, k)
    centers = pts[init_idx].copy()  # (k, 3)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max(1, n_lloyd_iters)):
        # Squared Euclidean distances (N, k)
        diff = pts[:, None, :] - centers[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        new_labels = np.argmin(dist_sq, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c in range(k):
            members = pts[labels == c]
            if len(members) > 0:
                centers[c] = members.mean(axis=0)

    # Compact any accidentally empty cluster IDs so IDs are strictly 0..k_eff-1
    unique_ids = np.unique(labels)
    if len(unique_ids) < k:
        remap = np.full(k, -1, dtype=np.int32)
        remap[unique_ids] = np.arange(len(unique_ids), dtype=np.int32)
        labels = remap[labels]
        k = len(unique_ids)

    return labels, int(k)
