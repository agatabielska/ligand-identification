"""Abstract batched inference adapter and flexible checkpoint discovery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from src.xai import DATASETS, DATASET_SLUGS, MODELS
from src.xai.types import PointCloudSample


@dataclass(frozen=True)
class CheckpointSpec:
    """Resolved checkpoint location and metadata for one (model, dataset, objective)."""

    model: str  # "minkloc", "spectral", "radialCNN"
    dataset: str  # "TU", "TP", "UP"
    objective: str  # "val_acc" or "min_val_loss"
    path: Path


class ModelAdapter(ABC):
    """Unified batched inference interface returning raw classification logits (B, C)."""

    model_name: str
    dataset_name: str
    objective: str
    checkpoint_path: Path

    @abstractmethod
    def predict_logits_batch(
        self,
        clouds: Sequence[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Run batched inference on ``(indices_zyx (N_i, 3), values (N_i,))`` clouds.

        Returns:
            ``(B, C)`` float32 raw logits (never softmaxed).
        """

    def predict_single(self, sample: PointCloudSample) -> np.ndarray:
        """Run unperturbed inference on one sample, returning ``(C,)`` raw logits."""
        logits = self.predict_logits_batch([(sample.indices_zyx, sample.values)], batch_size=1)
        return logits[0]

    def predict_empty(self) -> np.ndarray:
        """Run deterministic empty-cloud baseline inference, returning ``(C,)`` raw logits."""
        empty_idx = np.empty((0, 3), dtype=np.float32)
        empty_val = np.empty(0, dtype=np.float32)
        logits = self.predict_logits_batch([(empty_idx, empty_val)], batch_size=1)
        return logits[0]

    def predict_masked_batch(
        self,
        sample: PointCloudSample,
        masks: np.ndarray,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Evaluate ``(M, N)`` boolean point masks on ``sample`` in GPU batches."""
        masks_bool = np.asarray(masks, dtype=bool)
        if masks_bool.ndim != 2:
            raise ValueError(f"Expected 2D masks (M, N), got shape {masks_bool.shape}")
        idx = sample.indices_zyx
        vals = sample.values
        clouds = [(idx[m], vals[m]) for m in masks_bool]
        return self.predict_logits_batch(clouds, batch_size=batch_size)

    def close(self) -> None:
        """Release GPU or network resources if held."""
        return None


def _match_local_checkpoint(
    local_dir: Path,
    model: str,
    dataset: str,
    objective: str,
) -> Path | None:
    """Resolve spectral/e3nn or radialCNN checkpoint inside ``local_dir``.

    Supports flat naming (e.g. ``e3nn-UP-acc.ckpt``, ``e3nn-UP-loss.ckpt``,
    ``spectral-UP-min_val_loss.ckpt``, ``radialCNN-TU-acc.ckpt``) as well as
    subdirectory layout (``final-hpo-{model}-{dataset}/final-epoch=*.ckpt``).
    """
    if not local_dir.is_dir():
        return None

    model_aliases = (
        ("e3nn", "spectral") if model == "spectral" else ("radialCNN", "radialcnn", "radial")
    )
    obj_tokens = (
        ("acc", "val_acc")
        if objective == "val_acc"
        else ("loss", "min_val_loss", "val_loss")
    )

    # 1. Exact flat filename patterns first
    for alias in model_aliases:
        for tok in obj_tokens:
            for ext in (".ckpt", ".pt", ".pth"):
                cand = local_dir / f"{alias}-{dataset}-{tok}{ext}"
                if cand.is_file():
                    return cand

    # 2. Subdirectory layout (final-hpo-{model}-{dataset}[-min_val_loss]/final-epoch=*.ckpt)
    suffix = "-min_val_loss" if objective == "min_val_loss" else ""
    for alias in model_aliases:
        sub = local_dir / f"final-hpo-{alias}-{dataset}{suffix}"
        if sub.is_dir():
            ckpts = sorted(sub.glob("final-epoch=*.ckpt")) or sorted(sub.glob("*.ckpt"))
            if ckpts:
                return ckpts[0]

    # 3. Case-insensitive glob fallback inside local_dir
    ds_low = dataset.lower()
    for p in sorted(local_dir.glob("*.ckpt")):
        name_low = p.stem.lower()
        if not any(a.lower() in name_low for a in model_aliases):
            continue
        if f"-{ds_low}" not in name_low and f"_{ds_low}" not in name_low:
            continue
        is_loss_name = ("loss" in name_low) or ("min_val" in name_low)
        if objective == "min_val_loss" and is_loss_name:
            return p
        if objective == "val_acc" and not is_loss_name:
            return p

    return None


def _match_minkloc_checkpoint(
    minkloc_root: Path,
    local_dir: Path,
    dataset: str,
    objective: str,
) -> Path | None:
    """Resolve MinkLoc checkpoint archive in ``minkloc/{accuracy,loss}-optimized/``."""
    slug = DATASET_SLUGS[dataset]
    sub_name = "accuracy-optimized" if objective == "val_acc" else "loss-optimized"
    ckpt_dir = minkloc_root / sub_name
    if ckpt_dir.is_dir():
        unpacked = ckpt_dir / slug / "final.pt"
        if unpacked.is_file():
            return unpacked
        zips = sorted(ckpt_dir.glob(f"final-{slug}-*.zip"))
        if zips:
            return zips[0]

    # Fallback: check local_dir (including common spelling variants minkloc / minlock)
    if local_dir.is_dir():
        obj_tokens = ("acc", "val_acc") if objective == "val_acc" else ("loss", "min_val_loss")
        for prefix in ("minkloc", "minlock"):
            for tok in obj_tokens:
                cand = local_dir / f"{prefix}-{dataset}-{tok}.pt"
                if cand.is_file():
                    return cand
    return None


def discover_checkpoints(
    models: Sequence[str] = MODELS,
    datasets: Sequence[str] = DATASETS,
    objective: str = "val_acc",
    local_checkpoints_dir: Path = Path("final_models_original_pipeline"),
    minkloc_root: Path = Path("minkloc"),
) -> tuple[list[CheckpointSpec], list[tuple[str, str]]]:
    """Discover all available checkpoints for the requested (models, datasets, objective).

    Returns:
        ``(found_specs, missing_pairs)``
    """
    found: list[CheckpointSpec] = []
    missing: list[tuple[str, str]] = []
    for model in models:
        for dataset in datasets:
            if model == "minkloc":
                path = _match_minkloc_checkpoint(minkloc_root, local_checkpoints_dir, dataset, objective)
            else:
                path = _match_local_checkpoint(local_checkpoints_dir, model, dataset, objective)
            if path is not None:
                found.append(CheckpointSpec(model=model, dataset=dataset, objective=objective, path=path))
            else:
                missing.append((model, dataset))
    return found, missing
