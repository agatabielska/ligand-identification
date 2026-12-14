"""Step 1b: Train the default ensemble head on frozen, then fine-tuned, spectral backbones."""

from __future__ import annotations

from src.utils.set_seed import set_seed  # noqa: F401 - must precede CUDA init

import json
import math
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.experiments.ensemble3models.head import (
    DelayedEarlyStopping,
    EnsembleHeadModule,
    SynchronizedEnsembleLoader,
    evaluate_zero_head_ensemble,
)
from src.experiments.ensemble3models.train_3_models import (
    build_config,
    resolve_data_path,
    select_experiment,
)
from src.utils.experiment_cli import parse_experiment_args
from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.models.e3nn.ensemble import best_ckpt, load_model
from src.pipeline.data_loader import build_data, validate_data_dir
from src.utils.model_stats import log_model_params


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_ARGS = None


class _BestEpochTracker(pl.Callback):
    def __init__(self, monitor: str = "val_loss", mode: str = "min") -> None:
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.best_value = math.inf if mode == "min" else -math.inf
        self.best_epoch: int | None = None

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        val = float(value.detach().cpu())
        if not math.isfinite(val):
            return
        improved = val < self.best_value if self.mode == "min" else val > self.best_value
        if improved:
            self.best_value = val
            self.best_epoch = trainer.current_epoch + 1


def _resolve_backbone_dirs(experiment_cfg: DictConfig) -> list[Path]:
    """Resolve one complete ensemble run, preferring explicit run_id/checkpoints."""
    checkpoint_root = ROOT / "checkpoints"
    run_id = experiment_cfg.get("run_id")
    entries = list(experiment_cfg.models)
    if run_id:
        return [
            checkpoint_root / f"{run_id}-{entry.name}"
            if "checkpoint" not in entry
            else Path(entry.checkpoint)
            for entry in entries
        ]

    if any("checkpoint" in entry for entry in entries):
        return [
            Path(entry.checkpoint) if "checkpoint" in entry else checkpoint_root / entry.name
            for entry in entries
        ]

    candidates = []
    for model_dir in checkpoint_root.glob(f"*-{entries[0].name}"):
        prefix = model_dir.name[: -len(entries[0].name) - 1]
        dirs = [checkpoint_root / f"{prefix}-{entry.name}" for entry in entries]
        if all(directory.is_dir() and any(directory.glob("model-*.ckpt")) for directory in dirs):
            candidates.append((max(directory.stat().st_mtime for directory in dirs), dirs))
    if candidates:
        return max(candidates, key=lambda candidate: candidate[0])[1]

    return [checkpoint_root / entry.name for entry in entries]


def _ensemble_params_from_cfg(ensemble_cfg: DictConfig) -> dict:
    raw_unfreeze = ensemble_cfg.get("unfreeze_epoch", 10)
    return {
        "architecture": str(ensemble_cfg.get("architecture", "stacked_residual")),
        "head_block_type": str(ensemble_cfg.get("head_block_type", "linear")),
        "hidden_widths": tuple(ensemble_cfg.get("head_widths", ())),
        "gate_hidden": int(ensemble_cfg.get("gate_hidden", 64)),
        "head_dropout": float(ensemble_cfg.get("head_dropout", 0.2)),
        "normalization": str(ensemble_cfg.get("normalization", "LayerNorm")),
        "activation": str(ensemble_cfg.get("activation", "GELU")),
        "learning_rate": float(ensemble_cfg.learning_rate),
        "weight_decay": float(ensemble_cfg.weight_decay),
        "backbone_lr_scale": float(ensemble_cfg.get("backbone_lr_scale", 0.1)),
        "feature_noise": float(ensemble_cfg.get("feature_noise", 0.2)),
        "unfreeze_epoch": None if raw_unfreeze is None else int(raw_unfreeze),
        "scheduler": str(ensemble_cfg.get("scheduler", "ReduceLROnPlateau")),
        "scheduler_patience": int(ensemble_cfg.get("scheduler_patience", 2)),
        "fusion_temperature": float(ensemble_cfg.get("fusion_temperature", 1.0)),
        "base_logit_scale": float(ensemble_cfg.get("base_logit_scale", 1.0)),
        "calibrate_backbones": bool(ensemble_cfg.get("calibrate_backbones", False)),
        "fusion_space": str(ensemble_cfg.get("fusion_space", "logits")),
        "use_uncertainty_features": bool(
            ensemble_cfg.get("use_uncertainty_features", False)
        ),
        "use_cross_expert_attn": bool(ensemble_cfg.get("use_cross_expert_attn", False)),
        "attn_dim": int(ensemble_cfg.get("attn_dim", 128)),
        "attn_heads": int(ensemble_cfg.get("attn_heads", 4)),
        "use_zernike_moments": bool(ensemble_cfg.get("use_zernike_moments", False)),
        "zernike_max_order": int(ensemble_cfg.get("zernike_max_order", 6)),
        "zernike_embed_dim": int(ensemble_cfg.get("zernike_embed_dim", 64)),
        "use_shape_descriptors": bool(ensemble_cfg.get("use_shape_descriptors", False)),
        "shape_embed_dim": int(ensemble_cfg.get("shape_embed_dim", 64)),
        "backbone_dropout": float(ensemble_cfg.get("backbone_dropout", 0.0)),
        "soft_rank_weight": float(ensemble_cfg.get("soft_rank_weight", 0.0)),
        "soft_rank_temp": float(ensemble_cfg.get("soft_rank_temp", 1.0)),
        "mixup_alpha": float(ensemble_cfg.get("mixup_alpha", 0.0)),
        "epochs": int(ensemble_cfg.epochs),
    }


def run_training(experiment_cfg: DictConfig):
    if "experiments" in experiment_cfg:
        args = EXPERIMENT_ARGS or parse_experiment_args()
        experiment_cfg = select_experiment(
            experiment_cfg, args.experiment_number, args.run_id
        )
    ensemble_cfg = experiment_cfg.ensemble
    run_id = str(experiment_cfg.run_id)
    if len(experiment_cfg.models) != 3:
        raise ValueError("Expected exactly three backbone models.")

    model_cfgs = [build_config(model_cfg) for model_cfg in experiment_cfg.models]
    seed = int(experiment_cfg.get("seed", 42))
    set_seed(seed)
    pl.seed_everything(seed, workers=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbones = []
    run_dirs = _resolve_backbone_dirs(experiment_cfg)
    print(f"Loading backbone checkpoints from: {', '.join(map(str, run_dirs))}")
    for model_cfg, run_dir in zip(model_cfgs, run_dirs):
        if not run_dir.is_absolute():
            run_dir = ROOT / model_cfg.paths.model_checkpoint / run_dir
        backbones.append(load_model(best_ckpt(run_dir), device, ConfigurableSpectralModel))

    data_path = ensemble_cfg.get("data_path")
    data_cfgs = []
    for model_cfg, model_entry in zip(model_cfgs, experiment_cfg.models):
        source_path = model_entry.get("data_path", data_path or model_cfg.paths.data_dir)
        resolved = resolve_data_path(source_path)
        model_cfg.paths.data_dir = resolved
        model_cfg.seed = seed
        validate_data_dir(Path(resolved))
        data_cfgs.append(model_cfg)

    split_loaders = [build_data(cfg, "spectral") for cfg in data_cfgs]
    train_loader = SynchronizedEnsembleLoader(
        [loaders[0] for loaders in split_loaders], shuffle=True, seed=seed
    )
    val_loader = SynchronizedEnsembleLoader(
        [loaders[1] for loaders in split_loaders], shuffle=False, seed=seed
    )
    test_loader = SynchronizedEnsembleLoader(
        [loaders[2] for loaders in split_loaders], shuffle=False, seed=seed
    )

    num_classes = int(train_loader.num_classes)
    for idx, backbone in enumerate(backbones, start=1):
        if backbone.num_classes != num_classes:
            raise ValueError(
                f"Backbone {idx} was trained with {backbone.num_classes} classes, "
                f"but dataset has {num_classes} classes."
            )

    zero_head_val = evaluate_zero_head_ensemble(backbones, val_loader, num_classes, device)
    print(
        f"Zero-head val baseline ({run_id}): "
        f"val_loss={zero_head_val['loss']:.4f}, val_acc={zero_head_val['acc']:.4f}"
    )

    class_counts = torch.bincount(train_loader.y.view(-1), minlength=num_classes)
    params = _ensemble_params_from_cfg(ensemble_cfg)
    loss_cfg = (
        OmegaConf.to_container(ensemble_cfg.loss, resolve=True)
        if ensemble_cfg.get("loss") is not None
        else None
    )
    model = EnsembleHeadModule(
        backbones=backbones,
        num_classes=num_classes,
        params=params,
        class_counts=class_counts,
        loss_cfg=loss_cfg,
        use_validation_scheduler=True,
    )

    loss_name = str((loss_cfg or {}).get("name", "baseline"))
    loss_tags = [f"loss:{loss_name}"]
    if loss_name == "baseline":
        epsilon = float((loss_cfg or {}).get("label_smoothing", 0.05))
        loss_tags.append(f"label-smoothing:{epsilon}")
    elif loss_name == "logit_adjusted_ce":
        loss_tags.append(f"tau:{float(loss_cfg.get('tau', 1.0))}")
    elif loss_name == "focal":
        loss_tags.append(f"gamma:{float(loss_cfg.get('gamma', 2.0))}")

    dataset_family = OmegaConf.select(experiment_cfg, "dataset_family", default=None)
    tags = [
        str(experiment_cfg.wandb.experiment),
        f"run:{run_id}",
        f"seed:{seed}",
        "step1-head",
        "stacked-head",
        "three-models",
        *loss_tags,
    ]
    if dataset_family:
        tags.append(f"family:{dataset_family}")

    checkpoint_dir = ROOT / data_cfgs[0].paths.model_checkpoint / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    head_wandb_project = str(
        OmegaConf.select(
            experiment_cfg,
            "wandb.step1_head_project",
            default=experiment_cfg.wandb.project,
        )
        or experiment_cfg.wandb.project
    )
    logger = WandbLogger(
        project=head_wandb_project,
        name=f"{run_id}-{ensemble_cfg.name}",
        tags=tags,
        config=OmegaConf.to_container(experiment_cfg, resolve=True),
        resume="never",
    )
    wandb_run = logger.experiment
    param_stats = log_model_params(wandb_run, model)
    wandb_run.summary.update(
        {f"zero_head_val_{k}": v for k, v in zero_head_val.items()}
    )

    best_tracker = _BestEpochTracker(monitor="val_loss", mode="min")
    start_epoch = params["unfreeze_epoch"] if params["unfreeze_epoch"] is not None else 0
    trainer = pl.Trainer(
        max_epochs=int(ensemble_cfg.epochs),
        accelerator="auto",
        devices=data_cfgs[0].machine.devices,
        precision=data_cfgs[0].train.get("precision", "32-true"),
        gradient_clip_val=data_cfgs[0].train.gradient_clip_val,
        callbacks=[
            ModelCheckpoint(
                monitor="val_loss",
                mode="min",
                save_top_k=1,
                dirpath=str(checkpoint_dir),
                filename="head-{epoch:02d}-{val_loss:.4f}",
            ),
            DelayedEarlyStopping(
                start_epoch=start_epoch,
                monitor="val_loss",
                mode="min",
                patience=int(ensemble_cfg.patience),
            ),
            LearningRateMonitor(logging_interval="step"),
            best_tracker,
        ],
        logger=logger,
        deterministic=True,
    )

    evaluate_test = bool(OmegaConf.select(experiment_cfg, "train.evaluate_test", default=False))
    try:
        trainer.fit(model, train_loader, val_loader)
        best_val_results = trainer.validate(
            ckpt_path="best", dataloaders=val_loader, verbose=False
        )
        best_val_metrics = (
            {k: float(v) for k, v in best_val_results[0].items()}
            if best_val_results
            else {}
        )
        if best_val_metrics:
            wandb_run.summary.update(
                {f"best_{k}": v for k, v in best_val_metrics.items()}
            )
        if best_tracker.best_epoch is not None:
            wandb_run.summary["best_epoch"] = best_tracker.best_epoch

        summary = {
            "run_id": run_id,
            "experiment_number": str(experiment_cfg.get("experiment_number", "")),
            "dataset_family": dataset_family,
            "seed": seed,
            "num_classes": num_classes,
            "backbone_dirs": [str(p) for p in run_dirs],
            "best_epoch": best_tracker.best_epoch,
            "best_val_metrics": best_val_metrics,
            "zero_head_val_metrics": zero_head_val,
            "head_params": params,
            "model_params": param_stats,
            "wandb_run_path": getattr(wandb_run, "path", None),
        }
        (checkpoint_dir / "head_val_summary.json").write_text(json.dumps(summary, indent=2))

        if evaluate_test:
            test_results = trainer.test(ckpt_path="best", dataloaders=test_loader)
            if test_results:
                wandb_run.summary.update({k: float(v) for k, v in test_results[0].items()})
            return test_results
        return [best_val_metrics]
    finally:
        wandb_run.finish()


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(experiment_cfg: DictConfig):
    run_training(experiment_cfg)


if __name__ == "__main__":
    EXPERIMENT_ARGS = parse_experiment_args()
    main()
