"""Global scalar feature computation for spectral training."""

import math

import numpy as np
import torch


def complete_input_statistics(npz) -> torch.Tensor:
    """Compute 9 strictly O(3)-invariant scalar features."""
    coordinates = npz["indices"].astype(np.float64)
    density = np.maximum(npz["values"].astype(np.float64), 0)
    total = density.sum()
    weights = density / max(total, 1e-12)
    weighted_center = (coordinates * weights[:, None]).sum(0)
    centered = coordinates - weighted_center
    radius = np.linalg.norm(centered, axis=1)
    covariance = (centered * weights[:, None]).T @ centered
    eigenvalues = np.sqrt(np.clip(np.linalg.eigvalsh(covariance), 0, None))
    eff_points = math.log1p(
        (total * total) / max(float((density * density).sum()), 1e-12)
    )
    return torch.tensor(
        [
            math.log1p(len(density)),
            math.log1p(total),
            math.log1p(density.max(initial=0)),
            radius.max(initial=0),
            (weights * radius).sum(),
            *eigenvalues,
            eff_points,
        ],
        dtype=torch.float32,
    )
