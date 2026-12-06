"""Local GPU batched inference adapter for ConfigurableSpectralModel (e3nn)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.pipeline.dataset import BlobDataset
from src.xai.adapters.base import ModelAdapter


def _compute_global_stats_12(indices_zyx: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Exact match to ``src.pipeline.global_statistics.complete_input_statistics`` (12 scalars)."""
    coordinates = np.asarray(indices_zyx, dtype=np.float64)
    density = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = float(density.sum())
    weights = density / max(total, 1e-12)
    centered = coordinates - (coordinates * weights[:, None]).sum(axis=0)
    radius = np.linalg.norm(centered, axis=1)
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues = np.sqrt(np.clip(np.linalg.eigvalsh(covariance), 0.0, None))
    bounds = np.sort(coordinates.max(axis=0) - coordinates.min(axis=0))
    return np.array(
        [
            math.log1p(len(density)),
            math.log1p(total),
            math.log1p(float(density.max(initial=0.0))),
            float(radius.max(initial=0.0)),
            math.sqrt(max(float((weights * radius * radius).sum()), 0.0)),
            float((weights * radius).sum()),
            float(eigenvalues[0]),
            float(eigenvalues[1]),
            float(eigenvalues[2]),
            float(bounds[0]),
            float(bounds[1]),
            float(bounds[2]),
        ],
        dtype=np.float32,
    )


class SpectralAdapter(ModelAdapter):
    """Exact evaluation-pipeline batched inference adapter for ``ConfigurableSpectralModel``."""

    def __init__(
        self,
        checkpoint_path: Path,
        dataset_name: str,
        objective: str = "val_acc",
        max_points: int = 2000,
        device: torch.device | str | None = None,
    ) -> None:
        self.model_name = "spectral"
        self.dataset_name = dataset_name
        self.objective = objective
        self.checkpoint_path = Path(checkpoint_path)
        self.max_points = int(max_points)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = ConfigurableSpectralModel.load_from_checkpoint(
            self.checkpoint_path,
            map_location=self.device,
        )
        self.model.to(self.device).eval()
        self._empty_global_raw = self.model.global_mean.detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def predict_logits_batch(
        self,
        clouds: Sequence[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 128,
    ) -> np.ndarray:
        n_total = len(clouds)
        if n_total == 0:
            return np.empty((0, self.model.num_classes), dtype=np.float32)

        outputs: list[np.ndarray] = []
        use_globals = self.model.global_branch is not None

        for start in range(0, n_total, batch_size):
            chunk = clouds[start : start + batch_size]
            bsz = len(chunk)
            max_k = max((min(len(c[0]), self.max_points) for c in chunk), default=0)
            pad_len = max(1, max_k)

            x_np = np.zeros((bsz, pad_len, 4), dtype=np.float32)
            g_np = np.empty((bsz, 12), dtype=np.float32) if use_globals else None

            for i, (idx_zyx, vals) in enumerate(chunk):
                n_pts = int(len(idx_zyx))
                if n_pts == 0:
                    if g_np is not None:
                        g_np[i] = self._empty_global_raw
                    continue
                if n_pts > self.max_points:
                    idx_zyx = idx_zyx[: self.max_points]
                    vals = vals[: self.max_points]
                    n_pts = self.max_points

                if g_np is not None:
                    g_np[i] = _compute_global_stats_12(idx_zyx, vals)

                norm_coords = BlobDataset.pc_normalize(idx_zyx.astype(np.float64)).astype(np.float32)
                density = np.maximum(vals.astype(np.float32), 0.0)
                x_np[i, :n_pts, :3] = norm_coords
                x_np[i, :n_pts, 3] = density

            x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
            if use_globals and g_np is not None:
                g_t = torch.from_numpy(g_np).to(self.device, non_blocking=True)
                g_t = (g_t - self.model.global_mean) / self.model.global_std
                g_t = g_t[:, self.model.global_columns]
            else:
                g_t = None

            logits = self.model(x_t, global_values=g_t).float()
            outputs.append(logits.detach().cpu().numpy())

        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
