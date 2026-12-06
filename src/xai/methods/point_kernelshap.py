"""PointKernelSHAP: efficiency-constrained Shapley attribution over 3D superpoints."""

from __future__ import annotations

import math

import numpy as np

from src.xai.adapters.base import ModelAdapter
from src.xai.targets import logit_margin, min_keep_points
from src.xai.types import BaselinePrediction, MethodAttribution, PointCloudSample, XaiConfig


def _sample_shap_coalitions(
    sp_ids: np.ndarray,
    k: int,
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample paired antithetic coalitions ``(M, K)`` and their normalized Shapley weights."""
    if k <= 1:
        return np.ones((1, k), dtype=bool), np.ones(1, dtype=np.float64)

    n = sp_ids.shape[0]
    sp_counts = np.bincount(sp_ids, minlength=k)
    min_keep = min_keep_points(n)
    budget = max(cfg.n_shap, 2 * k)

    # Exact coalition-size distribution: P(|z| = s) proportional to (K - 1) / (s * (K - s))
    sizes = np.arange(1, k, dtype=np.int64)
    size_weights = (k - 1.0) / (sizes * (k - sizes))

    seen: set[bytes] = set()
    coalitions: list[np.ndarray] = []
    weights: list[float] = []

    def _try_add(z: np.ndarray) -> None:
        s = int(z.sum())
        if s <= 0 or s >= k:
            return
        # Guard against ultra-sparse collapses on small clouds unless single-superpoint
        if int(sp_counts[z].sum()) < min_keep and s > 1:
            return
        key = z.tobytes()
        if key in seen:
            return
        seen.add(key)
        coalitions.append(z)
        # KernelSHAP weight per coalition of size s: (K - 1) / (C(K, s) * s * (K - s))
        # Using log-comb for numerical stability and normalizing later
        log_w = math.log(k - 1.0) - math.lgamma(k + 1) + math.lgamma(s + 1) + math.lgamma(k - s + 1) - math.log(s * (k - s))
        weights.append(log_w)

    # 1. Exact enumeration of all s=1 and s=K-1 coalitions first (antithetic pairs)
    for j in range(k):
        if len(coalitions) >= budget:
            break
        z_single = np.zeros(k, dtype=bool)
        z_single[j] = True
        _try_add(z_single)
        _try_add(~z_single)

    # 2. Antithetic sampling for remaining budget over s in 2..K-2 (or 1..K-1)
    mid_sizes = np.arange(2, k - 1, dtype=np.int64) if k > 3 else sizes
    mid_w = (k - 1.0) / (mid_sizes * (k - mid_sizes))
    mid_probs = mid_w / mid_w.sum()

    max_attempts = budget * 6
    attempts = 0
    while len(coalitions) < budget and attempts < max_attempts:
        attempts += 1
        s = int(rng.choice(mid_sizes, p=mid_probs))
        z = np.zeros(k, dtype=bool)
        z[rng.choice(k, size=s, replace=False)] = True
        _try_add(z)
        if len(coalitions) < budget:
            _try_add(~z)

    if not coalitions:
        # Extreme tiny-cloud fallback: keep all single leave-one-out masks
        for j in range(k):
            z = np.ones(k, dtype=bool)
            z[j] = False
            coalitions.append(z)
            weights.append(0.0)

    log_w_arr = np.asarray(weights, dtype=np.float64)
    log_w_arr -= np.max(log_w_arr)
    w_arr = np.exp(log_w_arr)
    w_arr /= max(float(w_arr.sum()), 1e-12)
    return np.asarray(coalitions, dtype=bool), w_arr


def explain_point_kernelshap(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    baseline: BaselinePrediction,
    empty_logits: np.ndarray,
    sp_ids: np.ndarray,
    k: int,
    targets: list[tuple[str, int]],
    cfg: XaiConfig,
    rng: np.random.Generator,
) -> dict[str, MethodAttribution]:
    """Compute efficiency-constrained signed Shapley attributions over 3D superpoints."""
    n = sample.n_points
    if n == 0 or k == 0:
        return {
            tk: MethodAttribution("kernelshap", tk, c_idx, np.empty(0, dtype=np.float32), 0.0, float("nan"))
            for tk, c_idx in targets
        }

    coalitions, weights = _sample_shap_coalitions(sp_ids, k, cfg, rng)  # (M, K), (M,)
    point_masks = coalitions[:, sp_ids]  # (M, N)
    logits = adapter.predict_masked_batch(sample, point_masks, batch_size=cfg.batch_size)

    z_mat = coalitions.astype(np.float64)  # (M, K)
    zw = z_mat * weights[:, None]
    gram = zw.T @ z_mat + cfg.shap_ridge_eps * np.eye(k, dtype=np.float64)
    ones = np.ones(k, dtype=np.float64)

    try:
        u = np.linalg.solve(gram, ones)
    except np.linalg.LinAlgError:
        u = np.linalg.lstsq(gram, ones, rcond=None)[0]
    u_sum = float(np.sum(u))

    results: dict[str, MethodAttribution] = {}
    for target_kind, class_idx in targets:
        m_full = float(logit_margin(baseline.logits, class_idx))
        m_empty = float(logit_margin(empty_logits, class_idx))
        delta_tot = m_full - m_empty

        s = logit_margin(logits, class_idx).astype(np.float64)
        y = s - m_empty
        rhs = zw.T @ y
        try:
            phi_unc = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            phi_unc = np.linalg.lstsq(gram, rhs, rcond=None)[0]

        # Enforce exact Shapley efficiency: sum(phi) == m_full - m_empty
        if abs(u_sum) > 1e-12:
            phi = phi_unc + ((delta_tot - float(np.sum(phi_unc))) / u_sum) * u
        else:
            phi = phi_unc

        # Weighted surrogate R^2
        s_hat = m_empty + z_mat @ phi
        s_mean = float(np.sum(weights * s) / max(float(np.sum(weights)), 1e-12))
        ss_res = float(np.sum(weights * (s - s_hat) ** 2))
        ss_tot = float(np.sum(weights * (s - s_mean) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        phi_f32 = phi.astype(np.float32)
        scores = phi_f32[sp_ids].astype(np.float32)
        pert_range = float(np.max(s) - np.min(s)) if len(s) else 0.0
        results[target_kind] = MethodAttribution(
            method="kernelshap",
            target_kind=target_kind,
            target_class_idx=class_idx,
            scores=scores,
            pert_margin_range=pert_range,
            surrogate_r2=r2,
            extra={
                "phi_superpoints": phi_f32,
                "k_superpoints": k,
                "efficiency_target": float(delta_tot),
                "efficiency_sum": float(np.sum(phi)),
            },
        )
    return results
