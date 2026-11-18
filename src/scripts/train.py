from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, TensorDataset

from src.models.clifford.model import CliffordSteerableNetwork
from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.pipeline.data_loader import build_data, validate_data_dir
from src.utils.set_seed import set_seed

    
def build_spectral_training(cfg: DictConfig, loaders=None):
    loaders = loaders or build_data(cfg, "spectral")
    train_loader, validation_loader, test_loader = loaders

    model_cfg, train_cfg = cfg.model, cfg.train
    model = ConfigurableSpectralModel(
        num_classes=int(train_cfg.out_channels),
        loss_cfg=train_cfg.get("loss"),
        **OmegaConf.to_container(model_cfg, resolve=True),
    )
    
    if hasattr(train_loader, "y"):
        train_y = train_loader.y
    else:
        train_y = torch.cat([batch[1] for batch in train_loader], dim=0)
    model.set_class_counts(torch.bincount(train_y, minlength=model.num_classes))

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
    model = CliffordSteerableNetwork(
        p=model_cfg.p,
        q=model_cfg.q,
        in_channels=model_cfg.in_channels,
        hidden_channels=model_cfg.hidden_channels,
        classifier=model_cfg.classifier,
        out_channels=train_cfg.out_channels,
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
    checkpoint_dir = Path(cfg.paths.model_checkpoint) / (
        str(run_name) if run_name else logger.experiment.name
    )
    if any(checkpoint_dir.glob("*.ckpt")):
        wandb_run.finish()
        raise FileExistsError(f"{checkpoint_dir} already contains checkpoints.")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    early_stopping = cfg.train.early_stopping
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs,
        callbacks=[
            ModelCheckpoint(
                monitor=early_stopping.monitor,
                mode=early_stopping.mode,
                dirpath=str(checkpoint_dir),
                filename="model-{epoch:02d}-{val_loss:.2f}",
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
        ],
        accelerator="auto",
        devices=cfg.machine.devices,
        precision=cfg.train.get("precision", "32-true"),
        log_every_n_steps=10,
        logger=logger,
        gradient_clip_val=cfg.train.gradient_clip_val,
        deterministic=True,
    )
    try:
        trainer.fit(model, train_loader, validation_loader)
        best_path = trainer.checkpoint_callback.best_model_path
        if best_path:
            (checkpoint_dir / "best.txt").write_text(Path(best_path).name)
        trainer.test(ckpt_path="best", dataloaders=test_loader)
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
