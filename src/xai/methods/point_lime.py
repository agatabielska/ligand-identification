"""PointLIME / SMILE: 3D superpoint clustering + locally weighted linear surrogate."""

from __future__ import annotations

import numpy as np

from src.xai.adapters.base import ModelAdapter
from src.xai.targets import adaptive_keep_prob, logit_margin, min_keep_points
from src.xai.types import MethodAttribution, PointCloudSample, XaiConfig


def _sample_lime_coalitions(
    sp_ids: np.ndarray,
    k: int,
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample ``(M, K)`` binary superpoint coalitions with leave-one-out coverage and min-keep guard."""
    n = sp_ids.shape[0]
    m_total = max(cfg.n_lime, k + 4)
    sp_counts = np.bincount(sp_ids, minlength=k)
    min_keep = min_keep_points(n)
    p_keep = adaptive_keep_prob(n, cfg)

    rows: list[np.ndarray] = []
    # Include all K leave-one-out superpoint perturbations for low-variance local attribution
    for j in range(k):
        z = np.ones(k, dtype=bool)
        z[j] = False
        if int(sp_counts[z].sum()) >= min_keep or k <= 1:
            rows.append(z)

    # Sample remaining coalitions around adaptive keep ratio
    n_rem = max(0, m_total - len(rows))
    for _ in range(n_rem):
        # Mix local proximity (high keep prob) and broader perturbations
        p_draw = float(rng.uniform(p_keep, min(0.95, p_keep + 0.35)))
        z = rng.random(k) < p_draw
        if np.all(z) and k > 1:
            z[int(rng.integers(0, k))] = False
        if not np.any(z):
            z[int(rng.integers(0, k))] = True

        # Enforce min_keep points by turning on random dropped superpoints
        kept_pts = int(sp_counts[z].sum())
        if kept_pts < min_keep:
            dropped = np.flatnonzero(~z)
            rng.shuffle(dropped)
            for idx in dropped:
                z[idx] = True
                kept_pts += int(sp_counts[idx])
                if kept_pts >= min_keep:
                    break
        rows.append(z)

    return np.asarray(rows, dtype=bool)


def explain_point_lime(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    sp_ids: np.ndarray,
    k: int,
    targets: list[tuple[str, int]],
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> dict[str, MethodAttribution]:
    """Compute signed PointLIME / SMILE attributions over deterministic 3D superpoints."""
    n = sample.n_points
    if n == 0 or k == 0:
        return {
            tk: MethodAttribution("lime", tk, c_idx, np.empty(0, dtype=np.float32), 0.0, float("nan"))
            for tk, c_idx in targets
        }

    coalitions = _sample_lime_coalitions(sp_ids, k, cfg, rng)  # (M, K)
    point_masks = coalitions[:, sp_ids]  # (M, N)
    logits = adapter.predict_masked_batch(sample, point_masks, batch_size=cfg.batch_size)

    # SMILE-style proximity kernel in dropped point-fraction space
    dropped_frac = 1.0 - (point_masks.sum(axis=1) / float(max(n, 1)))
    sigma = max(cfg.lime_kernel_width, 1e-3)
    weights = np.exp(-0.5 * (dropped_frac / sigma) ** 2).astype(np.float64)

    # Weighted Ridge with unpenalized intercept: [1, Z]
    m = coalitions.shape[0]
    x_mat = np.concatenate([np.ones((m, 1), dtype=np.float64), coalitions.astype(np.float64)], axis=1)
    xw = x_mat * weights[:, None]
    gram = xw.T @ x_mat
    reg = np.zeros(k + 1, dtype=np.float64)
    reg[1:] = cfg.lime_ridge_alpha
    gram[np.diag_indices(k + 1)] += reg

    results: dict[str, MethodAttribution] = {}
    for target_kind, class_idx in targets:
        y = logit_margin(logits, class_idx).astype(np.float64)
        rhs = xw.T @ y
        try:
            theta = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(gram, rhs, rcond=None)[0]

        y_hat = x_mat @ theta
        w_sum = float(np.sum(weights))
        y_mean = float(np.sum(weights * y) / max(w_sum, 1e-12))
        ss_res = float(np.sum(weights * (y - y_hat) ** 2))
        ss_tot = float(np.sum(weights * (y - y_mean) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        beta = theta[1:].astype(np.float32)  # (K,)
        scores = beta[sp_ids].astype(np.float32)
        pert_range = float(np.max(y) - np.min(y)) if len(y) else 0.0
        results[target_kind] = MethodAttribution(
            method="lime",
            target_kind=target_kind,
            target_class_idx=class_idx,
            scores=scores,
            pert_margin_range=pert_range,
            surrogate_r2=r2,
            extra={"beta_superpoints": beta, "k_superpoints": k},
        )
    return results
