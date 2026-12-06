"""Modular model-agnostic 3D point-cloud Explainability (XAI) package."""

from __future__ import annotations

METHODS: tuple[str, ...] = ("rise", "occlusion", "lime", "kernelshap")
METHOD_LABELS: dict[str, str] = {
    "rise": "3D RISE / OccAM",
    "occlusion": "Spherical Occlusion",
    "lime": "PointLIME / SMILE",
    "kernelshap": "PointKernelSHAP",
}

DATASETS: tuple[str, ...] = ("TU", "TP", "UP")
DATASET_TO_CLOUD_KEY: dict[str, str] = {
    "TU": "thresholded_uniform",
    "TP": "thresholded_probabilistic",
    "UP": "unthresholded_probabilistic",
}
DATASET_SLUGS: dict[str, str] = {
    "TU": "thresholded-transform-uniform",
    "TP": "thresholded-transform-probabilistic",
    "UP": "unthresholded-transform-probabilistic",
}

MODELS: tuple[str, ...] = ("minkloc", "spectral", "radialCNN")
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "minkloc": "MinkLoc",
    "spectral": "Spectral (e3nn)",
    "radialCNN": "RadialCNN",
}
MODEL_CSV_NAMES: dict[str, str] = {
    "minkloc": "minkloc",
    "spectral": "spectral",
    "radialCNN": "radialCNN",
}

CURVE_STEPS: int = 21  # 0%, 5%, ..., 100%
VOXEL_SIZE_ANGSTROM: float = 0.2
