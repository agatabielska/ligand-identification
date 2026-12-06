"""Core dataclasses and configuration presets for 3D point-cloud XAI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.xai import CURVE_STEPS, VOXEL_SIZE_ANGSTROM


@dataclass(frozen=True)
class PointCloudSample:
    """Sparse 3D point cloud loaded in exact viewer/model point order (values > 0)."""

    sample_id: str
    dataset: str  # "TU", "TP", "UP"
    true_class: str
    true_class_idx: int
    indices_zyx: np.ndarray  # (N, 3) float32 voxel indices in (z, y, x) order
    values: np.ndarray  # (N,) float32 positive densities
    coords_angstrom: np.ndarray  # (N, 3) float32 physical (X, Y, Z) in Angstrom
    shape_zyx: tuple[int, int, int]

    @property
    def n_points(self) -> int:
        return int(self.values.shape[0])

    @classmethod
    def from_npz(
        cls,
        path: Path,
        sample_id: str,
        dataset: str,
        true_class: str,
        true_class_idx: int,
    ) -> "PointCloudSample":
        with np.load(path) as f:
            if {"indices", "values", "shape"} <= set(f.files):
                shape_zyx = tuple(int(v) for v in f["shape"])
                idx_zyx = f["indices"].astype(np.float32)
                raw_vals = f["values"].astype(np.float32)
                pos_mask = raw_vals > 0
                idx_zyx = idx_zyx[pos_mask]
                raw_vals = raw_vals[pos_mask]
            else:
                dense = f[f.files[0]].astype(np.float32)
                shape_zyx = tuple(int(v) for v in dense.shape)
                idx_int = np.argwhere(dense > 0)
                idx_zyx = idx_int.astype(np.float32)
                raw_vals = (
                    dense[tuple(idx_int.T)].astype(np.float32)
                    if len(idx_int)
                    else np.empty(0, dtype=np.float32)
                )

        coords_ang = (
            idx_zyx[:, [2, 1, 0]].astype(np.float32) * np.float32(VOXEL_SIZE_ANGSTROM)
            if len(idx_zyx)
            else np.empty((0, 3), dtype=np.float32)
        )
        return cls(
            sample_id=sample_id,
            dataset=dataset,
            true_class=true_class,
            true_class_idx=true_class_idx,
            indices_zyx=np.ascontiguousarray(idx_zyx, dtype=np.float32),
            values=np.ascontiguousarray(raw_vals, dtype=np.float32),
            coords_angstrom=np.ascontiguousarray(coords_ang, dtype=np.float32),
            shape_zyx=shape_zyx,
        )


@dataclass(frozen=True)
class BaselinePrediction:
    """Unperturbed model prediction and raw logit margins on one sample."""

    logits: np.ndarray  # (C,) float32
    pred_idx: int
    pred_class: str
    pred_prob: float
    pred_margin: float
    true_idx: int
    true_class: str
    true_prob: float
    true_margin: float
    true_rank: int
    runner_up_idx: int
    runner_up_class: str
    is_misclassified: bool
    eval_mismatch: bool = False
    csv_prob_diff: float = 0.0


@dataclass(frozen=True)
class XaiConfig:
    """Hyperparameters for all 4 perturbation methods and faithfulness metrics."""

    n_rise: int = 384
    rise_cell_min_ang: float = 1.2
    rise_cell_max_ang: float = 3.0
    n_occlusion_centers: int = 96
    occlusion_radii_ang: tuple[float, ...] = (1.4, 2.4)
    occlusion_max_drop_frac: float = 0.40
    n_lime: int = 256
    lime_kernel_width: float = 0.35
    lime_ridge_alpha: float = 1.0
    n_shap: int = 256
    shap_ridge_eps: float = 1e-4
    sp_k_min: int = 8
    sp_k_max: int = 20
    sp_target_pts: int = 125
    base_keep_prob: float = 0.50
    small_cloud_threshold: int = 500
    small_cloud_max_keep_prob: float = 0.80
    curve_steps: int = CURVE_STEPS
    flat_score_std_eps: float = 1e-4
    flat_margin_range_eps: float = 0.05
    default_pred_del90_ratio: float = 0.80
    batch_size: int = 128
    seed: int = 42

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "XaiConfig":
        presets: dict[str, dict[str, Any]] = {
            "fast": {
                "n_rise": 192,
                "n_occlusion_centers": 64,
                "n_lime": 128,
                "n_shap": 128,
            },
            "standard": {
                "n_rise": 384,
                "n_occlusion_centers": 96,
                "n_lime": 256,
                "n_shap": 256,
            },
            "hq": {
                "n_rise": 768,
                "n_occlusion_centers": 128,
                "n_lime": 512,
                "n_shap": 512,
            },
        }
        if preset not in presets:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(presets)}")
        kwargs = dict(presets[preset])
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rise": self.n_rise,
            "rise_cell_min_ang": self.rise_cell_min_ang,
            "rise_cell_max_ang": self.rise_cell_max_ang,
            "n_occlusion_centers": self.n_occlusion_centers,
            "occlusion_radii_ang": list(self.occlusion_radii_ang),
            "occlusion_max_drop_frac": self.occlusion_max_drop_frac,
            "n_lime": self.n_lime,
            "lime_kernel_width": self.lime_kernel_width,
            "lime_ridge_alpha": self.lime_ridge_alpha,
            "n_shap": self.n_shap,
            "shap_ridge_eps": self.shap_ridge_eps,
            "sp_k_min": self.sp_k_min,
            "sp_k_max": self.sp_k_max,
            "sp_target_pts": self.sp_target_pts,
            "base_keep_prob": self.base_keep_prob,
            "small_cloud_threshold": self.small_cloud_threshold,
            "small_cloud_max_keep_prob": self.small_cloud_max_keep_prob,
            "curve_steps": self.curve_steps,
            "batch_size": self.batch_size,
            "seed": self.seed,
        }


@dataclass
class MethodAttribution:
    """Raw signed per-point attribution output from a single perturbation method."""

    method: str
    target_kind: str  # "pred" or "true"
    target_class_idx: int
    scores: np.ndarray  # (N,) float32 signed attribution
    pert_margin_range: float  # max(s) - min(s) across perturbed samples
    surrogate_r2: float = float("nan")
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class FaithfulnessResult:
    """Faithfulness curves, AUCs, and diagnostic flags for one (sample, target, method)."""

    method: str
    target_kind: str
    target_class_idx: int
    target_class: str
    del_curve: np.ndarray  # (T,) float32 raw logit margins
    ins_curve: np.ndarray  # (T,) float32 raw logit margins
    deletion_auc: float
    insertion_auc: float
    ins_del_gap: float
    norm_deletion_auc: float
    norm_insertion_auc: float
    baseline_margin: float
    empty_margin: float
    pert_margin_range: float
    score_std: float
    surrogate_r2: float
    is_small_cloud: bool
    is_flat_attribution: bool
    is_default_prediction: bool
    empty_pred_class: str
