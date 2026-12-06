"""Faithfulness (Insertion/Deletion AUC) and diagnostic flags for 3D XAI maps."""

from __future__ import annotations

import numpy as np

from src.xai import METHODS
from src.xai.adapters.base import ModelAdapter
from src.xai.targets import logit_margin
from src.xai.types import (
    BaselinePrediction,
    FaithfulnessResult,
    MethodAttribution,
    PointCloudSample,
    XaiConfig,
)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def evaluate_faithfulness_and_diagnostics(
    sample: PointCloudSample,
    adapter: ModelAdapter,
    baseline: BaselinePrediction,
    empty_logits: np.ndarray,
    classes: tuple[str, ...],
    attributions_by_method: dict[str, MethodAttribution],
    target_kind: str,
    target_class_idx: int,
    cfg: XaiConfig,
) -> dict[str, FaithfulnessResult]:
    """Compute Insertion/Deletion curves, AUCs, and diagnostic flags for all 4 methods in one batch."""
    n = sample.n_points
    t_steps = cfg.curve_steps
    fracs = np.linspace(0.0, 1.0, t_steps, dtype=np.float64)

    base_margin = float(logit_margin(baseline.logits, target_class_idx))
    empty_margin = float(logit_margin(empty_logits, target_class_idx))
    empty_pred_idx = int(np.argmax(empty_logits))
    empty_pred_class = classes[empty_pred_idx]

    methods_present = [m for m in METHODS if m in attributions_by_method]
    inner_steps = list(range(1, t_steps - 1))

    # Build all intermediate deletion & insertion masks across all methods in one deduplicated batch
    mask_bytes_to_uid: dict[bytes, int] = {}
    unique_masks: list[np.ndarray] = []
    lookup: dict[tuple[str, str, int], int] = {}

    if n > 0:
        for method in methods_present:
            scores = attributions_by_method[method].scores
            # Descending importance order (most supporting first); deterministic tie-break
            order = np.argsort(-scores, kind="stable")
            for step_i in inner_steps:
                k_top = int(round(fracs[step_i] * n))
                k_top = max(1, min(n - 1, k_top)) if n > 1 else n

                # Deletion: remove top k_top points
                del_mask = np.ones(n, dtype=bool)
                del_mask[order[:k_top]] = False
                d_key = np.packbits(del_mask).tobytes()
                uid = mask_bytes_to_uid.get(d_key)
                if uid is None:
                    uid = len(unique_masks)
                    mask_bytes_to_uid[d_key] = uid
                    unique_masks.append(del_mask)
                lookup[(method, "del", step_i)] = uid

                # Insertion: keep only top k_top points
                ins_mask = np.zeros(n, dtype=bool)
                ins_mask[order[:k_top]] = True
                i_key = np.packbits(ins_mask).tobytes()
                uid_i = mask_bytes_to_uid.get(i_key)
                if uid_i is None:
                    uid_i = len(unique_masks)
                    mask_bytes_to_uid[i_key] = uid_i
                    unique_masks.append(ins_mask)
                lookup[(method, "ins", step_i)] = uid_i

    if unique_masks:
        unique_arr = np.asarray(unique_masks, dtype=bool)
        unique_logits = adapter.predict_masked_batch(sample, unique_arr, batch_size=cfg.batch_size)
        unique_margins = logit_margin(unique_logits, target_class_idx).astype(np.float32)
    else:
        unique_margins = np.empty(0, dtype=np.float32)

    is_small = n < cfg.small_cloud_threshold
    span = base_margin - empty_margin
    del90_idx = int(np.argmin(np.abs(fracs - 0.90)))

    out: dict[str, FaithfulnessResult] = {}
    for method in methods_present:
        attr = attributions_by_method[method]
        del_curve = np.empty(t_steps, dtype=np.float32)
        ins_curve = np.empty(t_steps, dtype=np.float32)
        del_curve[0] = base_margin
        del_curve[-1] = empty_margin
        ins_curve[0] = empty_margin
        ins_curve[-1] = base_margin

        if n > 0:
            for step_i in inner_steps:
                del_curve[step_i] = unique_margins[lookup[(method, "del", step_i)]]
                ins_curve[step_i] = unique_margins[lookup[(method, "ins", step_i)]]
        else:
            del_curve[:] = empty_margin
            ins_curve[:] = empty_margin

        del_auc = _trapezoid(del_curve, fracs)
        ins_auc = _trapezoid(ins_curve, fracs)
        gap = ins_auc - del_auc

        if abs(span) > 1e-4:
            norm_del_auc = _trapezoid((del_curve - empty_margin) / span, fracs)
            norm_ins_auc = _trapezoid((ins_curve - empty_margin) / span, fracs)
        else:
            norm_del_auc = float("nan")
            norm_ins_auc = float("nan")

        score_std = float(np.std(attr.scores)) if n > 0 else 0.0
        is_flat = (score_std < cfg.flat_score_std_eps) or (
            attr.pert_margin_range < cfg.flat_margin_range_eps
        )
        # Default-prediction diagnostic: empty cloud already predicts the target class
        # OR deleting 90% of top-ranked points still preserves >80% of positive margin
        is_default = (empty_pred_idx == target_class_idx) or (
            base_margin > 0.25
            and float(del_curve[del90_idx]) > cfg.default_pred_del90_ratio * base_margin
        )

        out[method] = FaithfulnessResult(
            method=method,
            target_kind=target_kind,
            target_class_idx=target_class_idx,
            target_class=classes[target_class_idx],
            del_curve=del_curve,
            ins_curve=ins_curve,
            deletion_auc=del_auc,
            insertion_auc=ins_auc,
            ins_del_gap=gap,
            norm_deletion_auc=norm_del_auc,
            norm_insertion_auc=norm_ins_auc,
            baseline_margin=base_margin,
            empty_margin=empty_margin,
            pert_margin_range=attr.pert_margin_range,
            score_std=score_std,
            surrogate_r2=attr.surrogate_r2,
            is_small_cloud=is_small,
            is_flat_attribution=is_flat,
            is_default_prediction=is_default,
            empty_pred_class=empty_pred_class,
        )
    return out
