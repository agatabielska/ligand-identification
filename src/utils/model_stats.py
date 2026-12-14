"""Shared helpers for counting model parameters and logging them to W&B."""

from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn


def _count_param_tensors(params: Iterable[nn.Parameter]) -> dict[str, int | float]:
    """Count unique parameter tensors (handles weight tying cleanly)."""
    seen: set[int] = set()
    total = 0
    trainable = 0
    total_bytes = 0
    for param in params:
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        numel = int(param.numel())
        total += numel
        if param.requires_grad:
            trainable += numel
        total_bytes += numel * int(param.element_size())
    return {
        "total_params": total,
        "trainable_params": trainable,
        "non_trainable_params": total - trainable,
        "params_mb": round(total_bytes / (1024 * 1024), 4),
    }


def count_parameters(module: nn.Module) -> dict[str, int | float]:
    """Return total, trainable, non-trainable parameter counts and size in MB."""
    return _count_param_tensors(module.parameters())


def collect_model_param_stats(model: nn.Module) -> dict[str, int | float]:
    """Collect structured parameter counts for any model (backbone, head, minkloc, etc.)."""
    overall = count_parameters(model)
    stats: dict[str, int | float] = {
        "model/total_params": overall["total_params"],
        "model/trainable_params": overall["trainable_params"],
        "model/non_trainable_params": overall["non_trainable_params"],
        "model/params_mb": overall["params_mb"],
    }

    # Ensemble head module (EnsembleHeadModule wrapping EnsembleHead with backbones)
    ensemble_head = getattr(model, "head", None)
    if (
        ensemble_head is not None
        and hasattr(ensemble_head, "backbones")
        and hasattr(ensemble_head, "head_parameters")
    ):
        head_counts = _count_param_tensors(ensemble_head.head_parameters())
        backbones_counts = count_parameters(ensemble_head.backbones)
        stats.update(
            {
                "model/head_total_params": head_counts["total_params"],
                "model/head_trainable_params": head_counts["trainable_params"],
                "model/head_non_trainable_params": head_counts["non_trainable_params"],
                "model/backbones_total_params": backbones_counts["total_params"],
                "model/backbones_trainable_params": backbones_counts["trainable_params"],
                "model/backbones_non_trainable_params": backbones_counts["non_trainable_params"],
            }
        )
        for idx, backbone in enumerate(ensemble_head.backbones, start=1):
            b_counts = count_parameters(backbone)
            stats[f"model/backbone{idx}_params"] = b_counts["total_params"]

        unfreeze_epoch = getattr(model, "unfreeze_epoch", None)
        if unfreeze_epoch is not None:
            trainable_after = int(head_counts["trainable_params"]) + int(
                backbones_counts["total_params"]
            )
            stats["model/trainable_params_after_unfreeze"] = trainable_after
            stats["model/non_trainable_params_after_unfreeze"] = (
                int(overall["total_params"]) - trainable_after
            )
        return stats

    # Spectral e3nn radial-shell model (ConfigurableSpectralModel)
    if (
        isinstance(getattr(model, "net", None), nn.Module)
        and isinstance(getattr(model, "head", None), nn.Module)
    ):
        stats["model/spectral_net_params"] = count_parameters(model.net)["total_params"]
        global_branch = getattr(model, "global_branch", None)
        stats["model/global_branch_params"] = (
            count_parameters(global_branch)["total_params"]
            if isinstance(global_branch, nn.Module)
            else 0
        )
        stats["model/classifier_head_params"] = count_parameters(model.head)["total_params"]

    return stats


def log_model_params(
    wandb_run: Any,
    model: nn.Module,
    *,
    update_config: bool = True,
) -> dict[str, int | float]:
    """Compute parameter counts and log them to a W&B run's summary and config."""
    stats = collect_model_param_stats(model)
    if wandb_run is not None:
        summary = getattr(wandb_run, "summary", None)
        if summary is not None:
            summary.update(stats)
        if update_config:
            config = getattr(wandb_run, "config", None)
            if config is not None:
                try:
                    config.update(stats, allow_val_change=True)
                except TypeError:
                    config.update(stats)
    return stats
