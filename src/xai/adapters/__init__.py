"""Unified batched inference adapters for local PyTorch models and Dockerized MinkLoc."""

from src.xai.adapters.base import (
    CheckpointSpec,
    ModelAdapter,
    discover_checkpoints,
)
from src.xai.adapters.minkloc_client import MinkLocAdapter
from src.xai.adapters.radial_adapter import RadialCNNAdapter
from src.xai.adapters.spectral_adapter import SpectralAdapter

__all__ = [
    "CheckpointSpec",
    "ModelAdapter",
    "discover_checkpoints",
    "SpectralAdapter",
    "RadialCNNAdapter",
    "MinkLocAdapter",
]
