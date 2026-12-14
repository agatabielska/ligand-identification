from src.utils.set_seed import set_seed  # noqa: F401 - must set CUBLAS_WORKSPACE_CONFIG before CUDA init

import json
import math
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.models.clifford.model import CliffordSteerableNetwork
from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.pipeline.data_loader import build_data, validate_data_dir
from src.utils.model_stats import log_model_params


class BestValTracker(pl.Callback):
    """Track the exact 1-indexed best epoch and per-epoch LR history during fit."""

    def __init__(self, monitor: str = "val_loss", mode: str = "min") -> None:
        super().__init__()
        self.monitor = monitor
        self.mode = mode
        self.best_value = math.inf if mode == "min" else -math.inf
        self.best_epoch: int | None = None
        self.epoch_lrs: list[float] = []
        self.total_epochs = 0

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        self.total_epochs = max(self.total_epochs, trainer.current_epoch + 1)
        if trainer.optimizers:
            self.epoch_lrs.append(float(trainer.optimizers[0].param_groups[0]["lr"]))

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


def _resolve_num_classes(train_cfg: DictConfig, train_loader) -> int:
    inferred = getattr(train_loader, "num_classes", None)
    configured = train_cfg.get("out_channels")
    if configured is None:
        if inferred is None:
            raise ValueError("Cannot infer num_classes: set train.out_channels explicitly.")
        return int(inferred)
    configured = int(configured)
    if inferred is not None and int(inferred) != configured:
        raise ValueError(
            f"Dataset has {inferred} classes, but train.out_channels={configured}. "
            "Update train.out_channels (or set it to null to infer automatically)."
        )
    return configured


def build_spectral_training(cfg: DictConfig, loaders=None):
    loaders = loaders or build_data(cfg, "spectral")
    train_loader, validation_loader, test_loader = loaders

    model_cfg, train_cfg = cfg.model, cfg.train
    num_classes = _resolve_num_classes(train_cfg, train_loader)
    model = ConfigurableSpectralModel(
        num_classes=num_classes,
        loss_cfg=train_cfg.get("loss"),
        **OmegaConf.to_container(model_cfg, resolve=True),
    )

    if hasattr(train_loader, "y"):
        train_y = train_loader.y
    else:
        train_y = torch.cat([batch[1] for batch in train_loader], dim=0)
    model.set_class_counts(torch.bincount(train_y.view(-1), minlength=model.num_classes))

    # train loader is of form (x, y, global_values), where global_values is a tensor of shape (N, 12)
    if hasattr(train_loader, "g"):
        global_train = train_loader.g
    else:
        global_train = torch.cat([batch[2] for batch in train_loader], dim=0)

    global_mean = global_train.mean(0)
    global_std = global_train.std(0).clamp_min(1e-6)
    model.global_mean.copy_(global_mean)
    model.global_std.copy_(global_std)
    return model, loaders


def build_clifford_training(cfg: DictConfig, loaders=None):
    train_loader, validation_loader, test_loader = loaders or build_data(cfg, "clifford")
    model_cfg, train_cfg = cfg.model, cfg.train
    num_classes = _resolve_num_classes(train_cfg, train_loader)
    model = CliffordSteerableNetwork(
        p=model_cfg.p,
        q=model_cfg.q,
        in_channels=model_cfg.in_channels,
        hidden_channels=model_cfg.hidden_channels,
        classifier=model_cfg.classifier,
        out_channels=num_classes,
        n_shells=model_cfg.n_shells,
        kernel_size=model_cfg.kernel_size,
        learning_rate=model_cfg.learning_rate,
        weight_decay=model_cfg.weight_decay,
    )
    return model, (train_loader, validation_loader, test_loader)


TRAINING_BUILDERS = {
    "spectral": build_spectral_training,
    "clifford": build_clifford_training,
}


def run_training(cfg: DictConfig, data_loaders=None):
    model_type = cfg.model.type
    if model_type not in TRAINING_BUILDERS:
        raise ValueError(f"Unknown model type: {model_type}")

    run_name = cfg.wandb.get("run_name")

    # Fail fast, before anything is created, if this run would reuse a folder.
    if run_name:
        planned_dir = Path(cfg.paths.model_checkpoint) / str(run_name)
        if any(planned_dir.glob("*.ckpt")):
            raise FileExistsError(
                f"{planned_dir} already contains checkpoints; "
                "use a new --run-id or delete the folder."
            )

    model, (train_loader, validation_loader, test_loader) = TRAINING_BUILDERS[model_type](
        cfg, data_loaders
    )
    logger_kwargs = {
        "project": cfg.wandb.get("project", "ligand-identification"),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if cfg.wandb.run_name is not None:
        logger_kwargs["name"] = cfg.wandb.run_name
    if cfg.wandb.get("tags"):
        logger_kwargs["tags"] = list(cfg.wandb.tags)
    logger_kwargs["resume"] = "never"
    logger = WandbLogger(**logger_kwargs)
    wandb_run = logger.experiment
    param_stats = log_model_params(wandb_run, model)
    checkpoint_dir = Path(cfg.paths.model_checkpoint) / (
        str(run_name) if run_name else logger.experiment.name
    )
    if any(checkpoint_dir.glob("*.ckpt")):
        wandb_run.finish()
        raise FileExistsError(f"{checkpoint_dir} already contains checkpoints.")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    early_stopping = cfg.train.early_stopping
    val_tracker = BestValTracker(
        monitor=early_stopping.monitor,
        mode=early_stopping.mode,
    )
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs,
        callbacks=[
            ModelCheckpoint(
                monitor=early_stopping.monitor,
                mode=early_stopping.mode,
                dirpath=str(checkpoint_dir),
                filename="model-{epoch:02d}-{val_loss:.4f}",
                save_top_k=3,
                save_last=True,
            ),
            EarlyStopping(
                monitor=early_stopping.monitor,
                mode=early_stopping.mode,
                patience=early_stopping.patience,
                verbose=True,
            ),
            LearningRateMonitor(logging_interval="step"),
            val_tracker,
        ],
        accelerator="auto",
        devices=cfg.machine.devices,
        precision=cfg.train.get("precision", "32-true"),
        log_every_n_steps=10,
        logger=logger,
        gradient_clip_val=cfg.train.gradient_clip_val,
        deterministic=True,
    )
    evaluate_test = bool(cfg.train.get("evaluate_test", True))
    try:
        trainer.fit(model, train_loader, validation_loader)
        best_path = trainer.checkpoint_callback.best_model_path
        if best_path:
            (checkpoint_dir / "best.txt").write_text(Path(best_path).name)

        best_val_results = trainer.validate(
            ckpt_path="best", dataloaders=validation_loader, verbose=False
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
        if val_tracker.best_epoch is not None:
            wandb_run.summary["best_epoch"] = val_tracker.best_epoch

        summary = {
            "run_name": str(run_name) if run_name else str(wandb_run.name),
            "wandb_run_path": getattr(wandb_run, "path", None),
            "data_dir": str(cfg.paths.data_dir),
            "num_classes": int(model.num_classes),
            "seed": int(cfg.seed),
            "max_epochs_configured": int(cfg.train.epochs),
            "total_epochs_trained": int(val_tracker.total_epochs),
            "monitor": str(early_stopping.monitor),
            "mode": str(early_stopping.mode),
            "best_epoch": val_tracker.best_epoch,
            "best_val_loss": float(best_val_metrics.get("val_loss", val_tracker.best_value)),
            "best_val_metrics": best_val_metrics,
            "best_checkpoint": Path(best_path).name if best_path else None,
            "epoch_lrs": val_tracker.epoch_lrs,
            "learning_rate": float(cfg.model.get("learning_rate", 0.0)),
            "weight_decay": float(cfg.model.get("weight_decay", 0.0)),
            "warmup_frac": float(cfg.model.get("warmup_frac", 0.0)),
            "model_params": param_stats,
        }
        (checkpoint_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))

        if evaluate_test:
            trainer.test(ckpt_path="best", dataloaders=test_loader)
        return summary
    finally:
        wandb_run.finish()


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.seed)

    pl.seed_everything(cfg.seed, workers=True)
    validate_data_dir(Path(cfg.paths.data_dir))
    run_training(cfg)


if __name__ == "__main__":
    main()
