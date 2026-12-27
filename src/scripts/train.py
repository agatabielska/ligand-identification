import re
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import ConcatDataset, DataLoader

from src.models.radialCNN.model import RadialShellCNN1d
from src.models.spectral.model import SphericalSpectralModel
from src.pipeline.data_loader import build_data, validate_data_dir
from src.pipeline.precompute import load_or_precompute_spectral
from src.utils.set_seed import set_seed


def _merge_loaders(train_loader, validation_loader):
    if isinstance(train_loader, DataLoader) and isinstance(validation_loader, DataLoader):
        return DataLoader(
            ConcatDataset([train_loader.dataset, validation_loader.dataset]),
            batch_size=train_loader.batch_size,
            shuffle=True,
            collate_fn=train_loader.collate_fn,
            num_workers=train_loader.num_workers,
            pin_memory=train_loader.pin_memory,
            drop_last=train_loader.drop_last,
            persistent_workers=train_loader.num_workers > 0 and train_loader.persistent_workers,
        )

    x = torch.cat((train_loader.x, validation_loader.x.to(train_loader.x.device)))
    y = torch.cat((train_loader.y, validation_loader.y.to(train_loader.y.device)))
    globals_ = None
    if train_loader.g is not None and validation_loader.g is not None:
        globals_ = torch.cat(
            (train_loader.g, validation_loader.g.to(train_loader.g.device))
        )
    return _MergedTensorLoader(x, y, globals_, train_loader.batch_size)


class _MergedTensorLoader:
    def __init__(self, x, y, globals_, batch_size):
        self.x, self.y, self.g = x, y, globals_
        self.batch_size = batch_size

    def __len__(self):
        return len(self.y) // self.batch_size

    def __iter__(self):
        order = torch.randperm(len(self.y), device=self.y.device)
        for index in range(len(self)):
            batch = order[index * self.batch_size : (index + 1) * self.batch_size]
            values = (self.x[batch], self.y[batch])
            yield (*values, self.g[batch]) if self.g is not None else values


def build_spectral_training(cfg: DictConfig):
    train_loader, validation_loader, test_loader = load_or_precompute_spectral(cfg)
    if cfg.train.use_train_val:
        train_loader = _merge_loaders(train_loader, validation_loader)
        validation_loader = None

    set_seed(cfg.random_seed)
    model_cfg, train_cfg = cfg.model, cfg.train
    model = SphericalSpectralModel(
        num_classes=int(train_cfg.out_channels),
        precomputed=True,
        **OmegaConf.to_container(model_cfg, resolve=True),
    )

    # train loader is of form (x, y, global_values), where global_values is a tensor of shape (N, 9)
    if hasattr(train_loader, "g"):
        global_train = train_loader.g
    else:
        global_train = torch.cat([batch[2] for batch in train_loader], dim=0)

    global_mean = global_train.mean(0)
    global_std = global_train.std(0).clamp_min(1e-6)
    model.global_mean.copy_(global_mean)
    model.global_std.copy_(global_std)
    return model, (train_loader, validation_loader, test_loader)


def build_radialCNN_training(cfg: DictConfig):
    train_loader, validation_loader, test_loader = build_data(cfg, "radialCNN")
    if cfg.train.use_train_val:
        train_loader = _merge_loaders(train_loader, validation_loader)
        validation_loader = None
    model_cfg, train_cfg = cfg.model, cfg.train
    model = RadialShellCNN1d(
        shell_dim=model_cfg.shell_dim,
        latent_dim=model_cfg.latent_dim,
        in_channels=model_cfg.in_channels,
        hidden_channels=model_cfg.hidden_channels,
        classifier_hidden=model_cfg.classifier_hidden,
        num_classes=train_cfg.out_channels,
        n_shells=model_cfg.n_shells,
        kernel_size=model_cfg.kernel_size,
        learning_rate=model_cfg.learning_rate,
        weight_decay=model_cfg.weight_decay,
    )
    return model, (train_loader, validation_loader, test_loader)


TRAINING_BUILDERS = {
    "spectral": build_spectral_training,
    "radialCNN": build_radialCNN_training,
}

DATASET_KEYS = {
    "thresholded_transform_probabilistic": "TP",
    "thresholded_transform_uniform": "TU",
    "unthresholded_transform_probabilistic": "UP",
}


def _configure_train_val_optimizers(model):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=model.learning_rate, weight_decay=model.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=model.scheduler_factor,
        patience=model.scheduler_patience,
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": scheduler, "monitor": "train_loss"},
    }


def _checkpoint_run_name(cfg: DictConfig) -> str:
    name = Path(cfg.paths.data_dir).name
    pattern = rf"({'|'.join(map(re.escape, DATASET_KEYS))})(?:_(\d+)pts|_full)?"
    match = re.fullmatch(pattern, name)
    if not match:
        raise ValueError(f"Unsupported dataset directory: {name!r}; expected TP/TU/UP.")
    if name.endswith("_full"):
        return f"{cfg.model.type}_{DATASET_KEYS[match[1]]}_full"
    points = int(cfg.data.max_points)
    if int(match[2] or 2000) != points:
        raise ValueError(f"Dataset directory point count conflicts with data.max_points={points}.")
    suffix = f"_{points}pts" if points != 2000 else ""
    return f"{cfg.model.type}_{DATASET_KEYS[match[1]]}{suffix}"


def _select_spectral_config(cfg: DictConfig) -> None:
    name = Path(cfg.paths.data_dir).name
    pts = int(cfg.data.max_points)
    if cfg.model.type != "spectral" or name.endswith("_full") or pts == 2000:
        return
    ds = next((v for k, v in DATASET_KEYS.items() if name.startswith(k)), None)
    path = Path(__file__).resolve().parents[2] / f"configs/model/spectral_{ds}_{pts // 1000}k.yaml"
    if ds and path.exists():
        cfg.model = OmegaConf.load(path)


def run_training(cfg: DictConfig):
    model_type = cfg.model.type
    if model_type not in TRAINING_BUILDERS:
        raise ValueError(f"Unknown model type: {model_type}")

    model, (train_loader, validation_loader, test_loader) = TRAINING_BUILDERS[model_type](cfg)
    use_train_val = cfg.train.use_train_val
    if use_train_val and model_type == "radialCNN":
        model.configure_optimizers = lambda: _configure_train_val_optimizers(model)
    logger_kwargs = {
        "project": "ligand-identification",
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if cfg.wandb.run_name is not None:
        logger_kwargs["name"] = cfg.wandb.run_name
    logger = WandbLogger(**logger_kwargs)
    checkpoint_name = _checkpoint_run_name(cfg)
    checkpoint_dir = Path(cfg.paths.model_checkpoint) / checkpoint_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [LearningRateMonitor(logging_interval="step")]
    if use_train_val:
        callbacks.insert(
            0,
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="final-epoch={epoch:02d}",
                save_top_k=0,
                save_last=True,
            ),
        )
    else:
        early_stopping = cfg.train.early_stopping
        callbacks[:0] = [
            ModelCheckpoint(
                monitor=early_stopping.monitor,
                mode=early_stopping.mode,
                dirpath=str(checkpoint_dir),
                filename="final-epoch={epoch:02d}",
                save_top_k=1,
                save_last=True,
            ),
            EarlyStopping(
                monitor=early_stopping.monitor,
                mode=early_stopping.mode,
                patience=early_stopping.patience,
                verbose=True,
            ),
        ]
    trainer = pl.Trainer(
        max_epochs=cfg.model.epochs,
        callbacks=callbacks,
        accelerator="auto",
        devices=cfg.machine.devices,
        precision=cfg.train.get("precision", "32-true"),
        log_every_n_steps=10,
        logger=logger,
        gradient_clip_val=cfg.train.gradient_clip_val,
    )
    trainer.fit(model, train_loader, validation_loader)
    trainer.test(ckpt_path="last" if use_train_val else "best", dataloaders=test_loader)


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    set_seed(cfg.random_seed)
    validate_data_dir(Path(cfg.paths.data_dir))
    _select_spectral_config(cfg)
    run_training(cfg)


if __name__ == "__main__":
    main()