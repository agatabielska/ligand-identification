"""Target logit-margin scoring, adaptive keep-ratio helpers, and class metadata."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.xai import MODEL_CSV_NAMES
from src.xai.types import BaselinePrediction, XaiConfig


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z)
    exp_z = np.exp(z)
    return (exp_z / np.sum(exp_z)).astype(np.float32)


def logit_margin(logits: np.ndarray, class_idx: int) -> np.ndarray:
    """Compute raw logit margin m_c(z) = z_c - max_{j != c} z_j.

    Works on 1D ``(C,)`` or 2D ``(M, C)`` arrays without softmax saturation.
    """
    arr = np.asarray(logits, dtype=np.float32)
    target = arr[..., class_idx]
    other = np.array(arr, copy=True)
    other[..., class_idx] = -np.inf
    best_other = np.max(other, axis=-1)
    return (target - best_other).astype(np.float32)


def adaptive_keep_prob(n_points: int, cfg: XaiConfig) -> float:
    """Raise keep probability smoothly for small point clouds to avoid structural collapse."""
    if n_points >= cfg.small_cloud_threshold:
        return float(cfg.base_keep_prob)
    frac = max(0.0, min(1.0, (cfg.small_cloud_threshold - n_points) / float(cfg.small_cloud_threshold)))
    return float(cfg.base_keep_prob + (cfg.small_cloud_max_keep_prob - cfg.base_keep_prob) * frac)


def min_keep_points(n_points: int) -> int:
    """Minimum number of points retained in random perturbation masks."""
    if n_points <= 0:
        return 0
    return min(n_points, max(16, int(round(0.15 * n_points))))


def enforce_min_keep(
    mask: np.ndarray,
    min_keep: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ensure a boolean point mask retains at least ``min_keep`` points."""
    n = mask.shape[0]
    if n == 0 or min_keep <= 0:
        return mask
    kept = int(mask.sum())
    if kept >= min_keep:
        return mask
    out = mask.copy()
    dropped_idx = np.flatnonzero(~out)
    need = min(min_keep - kept, len(dropped_idx))
    if need > 0:
        restore = rng.choice(dropped_idx, size=need, replace=False)
        out[restore] = True
    return out


def build_baseline_prediction(
    logits_1d: np.ndarray,
    classes: tuple[str, ...],
    true_class: str,
    ref_csv_row: dict[str, str] | None = None,
    prob_tol: float = 1e-2,
) -> BaselinePrediction:
    """Summarize unperturbed logits and optionally check parity against evaluation CSV."""
    logits = np.asarray(logits_1d, dtype=np.float32).reshape(-1)
    probs = softmax_1d(logits)
    order = np.argsort(-logits, kind="stable")
    pred_idx = int(order[0])
    runner_up_idx = int(order[1]) if len(order) > 1 else pred_idx

    class_to_idx = {c: i for i, c in enumerate(classes)}
    true_idx = class_to_idx[true_class]
    true_rank = int(np.flatnonzero(order == true_idx)[0]) + 1

    pred_class = classes[pred_idx]
    pred_prob = float(probs[pred_idx])
    true_prob = float(probs[true_idx])
    pred_margin = float(logit_margin(logits, pred_idx))
    true_margin = float(logit_margin(logits, true_idx))

    eval_mismatch = False
    csv_prob_diff = 0.0
    if ref_csv_row is not None:
        csv_pred = ref_csv_row["predicted_class"].strip()
        csv_prob = float(ref_csv_row["model_certainty"])
        csv_prob_diff = abs(pred_prob - csv_prob)
        if csv_pred != pred_class or csv_prob_diff > prob_tol:
            eval_mismatch = True

    return BaselinePrediction(
        logits=logits,
        pred_idx=pred_idx,
        pred_class=pred_class,
        pred_prob=pred_prob,
        pred_margin=pred_margin,
        true_idx=true_idx,
        true_class=true_class,
        true_prob=true_prob,
        true_margin=true_margin,
        true_rank=true_rank,
        runner_up_idx=runner_up_idx,
        runner_up_class=classes[runner_up_idx],
        is_misclassified=(pred_idx != true_idx),
        eval_mismatch=eval_mismatch,
        csv_prob_diff=csv_prob_diff,
    )


def reference_csv_path(
    predictions_dir: Path,
    model: str,
    dataset: str,
    objective: str,
) -> Path:
    """Resolve the matching evaluation CSV path for baseline sanity checks."""
    csv_model = MODEL_CSV_NAMES[model]
    suffix = "-min_val_loss" if objective == "min_val_loss" else ""
    return predictions_dir / f"final-hpo-{csv_model}-{dataset}{suffix}.csv"


def load_reference_predictions(
    predictions_dir: Path,
    model: str,
    dataset: str,
    objective: str,
) -> tuple[tuple[str, ...], dict[str, dict[str, str]]]:
    """Load the deterministic 91-class sorted list and per-sample reference CSV rows."""
    csv_path = reference_csv_path(predictions_dir, model, dataset, objective)
    if not csv_path.is_file():
        # Fall back to any existing canonical CSV for the 91-class vocabulary
        fallback = predictions_dir / f"final-hpo-minkloc-{dataset}.csv"
        if not fallback.is_file():
            raise FileNotFoundError(f"Reference CSV not found: {csv_path}")
        csv_path = fallback
        use_rows = False
    else:
        use_rows = True

    rows_by_id: dict[str, dict[str, str]] = {}
    classes_set: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row["sample_identifier"].strip()
            t_cls = row["true_class"].strip()
            if not sid:
                continue
            classes_set.add(t_cls)
            if use_rows:
                rows_by_id[sid] = row
            else:
                rows_by_id[sid] = {"sample_identifier": sid, "true_class": t_cls}
    return tuple(sorted(classes_set)), rows_by_id
