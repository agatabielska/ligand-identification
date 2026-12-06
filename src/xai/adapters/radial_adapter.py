"""Local GPU batched inference adapter for RadialShellCNN1d."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.models.radialCNN.model import RadialShellCNN1d
from src.pipeline.dataset import BlobDataset
from src.xai.adapters.base import ModelAdapter


class RadialCNNAdapter(ModelAdapter):
    """Exact evaluation-pipeline batched inference adapter for ``RadialShellCNN1d``."""

    def __init__(
        self,
        checkpoint_path: Path,
        dataset_name: str,
        objective: str = "val_acc",
        max_points: int = 2000,
        device: torch.device | str | None = None,
    ) -> None:
        self.model_name = "radialCNN"
        self.dataset_name = dataset_name
        self.objective = objective
        self.checkpoint_path = Path(checkpoint_path)
        self.max_points = int(max_points)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = RadialShellCNN1d.load_from_checkpoint(
            self.checkpoint_path,
            map_location=self.device,
        )
        self.model.to(self.device).eval()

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
        for start in range(0, n_total, batch_size):
            chunk = clouds[start : start + batch_size]
            bsz = len(chunk)
            # RadialShellCNN uses fixed (B, 3, max_points) with trailing zero padding
            x_np = np.zeros((bsz, 3, self.max_points), dtype=np.float32)

            for i, (idx_zyx, _) in enumerate(chunk):
                n_pts = int(len(idx_zyx))
                if n_pts == 0:
                    continue
                if n_pts > self.max_points:
                    idx_zyx = idx_zyx[: self.max_points]
                    n_pts = self.max_points
                norm_coords = BlobDataset.pc_normalize(idx_zyx.astype(np.float64)).astype(np.float32)
                x_np[i, :, :n_pts] = norm_coords.T

            x_t = torch.from_numpy(x_np).to(self.device, non_blocking=True)
            logits = self.model(x_t).float()
            outputs.append(logits.detach().cpu().numpy())

        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
