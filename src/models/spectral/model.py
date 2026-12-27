"""Lightning model for spherical-spectral ligand classification."""

import math

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics

from src.models.spectral.encoder import SpectralEncoder
from src.models.spectral.spherical_harmonics import sh_coefficients
from src.utils.metrics import compute_metrics


NUM_GLOBAL_FEATURES = 9


class SphericalSpectralModel(pl.LightningModule):
    """Lightning model with spherical-spectral features (precomputed by default)."""

    def __init__(
        self,
        num_classes: int,
        *,
        learning_rate: float,
        weight_decay: float,
        n_shells: int,
        lmax: int,
        r_max: float,
        n_channels: int,
        n_mix: int,
        gram: str,
        bispec_lmax: int,
        use_globals: bool,
        glob_dim: int,
        widths: tuple[int, ...],
        head_dropout: float,
        feat_dropout: float,
        label_smoothing: float,
        warmup_frac: float,
        chunk_size: int,
        precomputed: bool = True,
        **_,
    ):
        super().__init__()
        if not widths:
            raise ValueError("widths must contain at least one hidden-layer width")

        self.save_hyperparameters()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.warmup_frac = warmup_frac
        self.chunk_size = chunk_size
        self.precomputed = precomputed
        self.register_buffer("global_mean", torch.zeros(NUM_GLOBAL_FEATURES))
        self.register_buffer("global_std", torch.ones(NUM_GLOBAL_FEATURES))

        self.encoder = SpectralEncoder(
            n_shells=n_shells,
            lmax=lmax,
            r_max=r_max,
            n_channels=n_channels,
            n_mix=n_mix,
            bispec_lmax=bispec_lmax,
            gram=gram,
        )

        d_in = self.encoder.out_dim
        if use_globals:
            self.global_branch = nn.Sequential(
                nn.BatchNorm1d(NUM_GLOBAL_FEATURES),
                nn.Linear(NUM_GLOBAL_FEATURES, glob_dim),
                nn.GELU(),
            )
            d_in += glob_dim
        else:
            self.global_branch = None

        layers: list[nn.Module] = [nn.BatchNorm1d(d_in)]
        if feat_dropout > 0:
            layers.append(nn.Dropout(feat_dropout))
        previous = d_in
        for index, width in enumerate(widths):
            layers.extend([nn.Linear(previous, width), nn.GELU()])
            if index < len(widths) - 1:
                layers.append(nn.Dropout(head_dropout))
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.head = nn.Sequential(*layers)
        self.val_recall = torchmetrics.Recall(
            num_classes=num_classes, average="macro", task="multiclass", zero_division=0
        )
        self.test_recall = torchmetrics.Recall(
            num_classes=num_classes, average="macro", task="multiclass", zero_division=0
        )

    def forward(
        self,
        x: torch.Tensor,
        global_features: torch.Tensor | None = None,
    ):
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.precomputed:
                required_dim = (self.encoder.lmax + 1) ** 2
                coefficients = x[:, :, :required_dim].float()
            else:
                coefficients = sh_coefficients(
                    x.float(),
                    lmax=self.encoder.lmax,
                    n_shells=self.encoder.n_shells,
                    r_max=self.encoder.r_max,
                    n_channels=self.encoder.n_channels,
                    chunk=self.chunk_size,
                )
            features = self.encoder(coefficients)
            if self.global_branch is not None:
                global_features = self.global_branch(global_features)
                features = torch.cat([features, global_features], dim=-1)
        return self.head(features)

    def training_step(self, batch, batch_idx):
        x, y, global_features = batch
        y = y.view(-1)
        if self.global_branch is not None:
            global_features = (global_features - self.global_mean) / self.global_std
        logits = self(x, global_features=global_features).float()
        loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=self.label_smoothing)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("train_acc", (logits.argmax(1) == y).float().mean(), on_step=False, on_epoch=True,
                 batch_size=x.size(0))
        return loss

    def _eval_step(self, batch, prefix: str, recall):
        x, y, global_features = batch
        y = y.view(-1)
        if self.global_branch is not None:
            global_features = (global_features - self.global_mean) / self.global_std
        logits = self(x, global_features=global_features).float()
        metrics = compute_metrics(logits, y, self.num_classes)
        recall.update(logits.argmax(1), y)
        for name, value in metrics.items():
            self.log(f"{prefix}_{name}", value, on_step=False, on_epoch=True, batch_size=x.size(0))
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        return self._eval_step(batch, "val", self.val_recall)

    def test_step(self, batch, batch_idx):
        return self._eval_step(batch, "test", self.test_recall)

    def on_validation_epoch_end(self):
        self.log("val_macro_recall", self.val_recall.compute())
        self.val_recall.reset()

    def on_test_epoch_end(self):
        self.log("test_macro_recall", self.test_recall.compute())
        self.test_recall.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        total = int(self.trainer.estimated_stepping_batches)
        warm = max(1, int(total * self.warmup_frac))

        def schedule(step):
            if step < warm:
                return (step + 1) / warm
            progress = min(1.0, (step - warm) / max(1, total - warm))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, schedule),
                "interval": "step",
            },
        }