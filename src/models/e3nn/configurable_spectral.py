"""The single configurable Lightning model for the retained spectral protocols."""

import math

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics

from src.models.e3nn.features import sh_coefficients
from src.models.e3nn.spectral_net import SpectralNet
from src.utils.metrics import compute_metrics


NUM_GLOBAL_FEATURES = 9


class ConfigurableSpectralModel(pl.LightningModule):
    """Raw point-cloud Lightning model with all spectral choices in its config."""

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
        pow_mode: str,
        gram: str,
        triples: str,
        bispec_lmax: int,
        norm: str,
        in_bn: bool,
        mix_bn: bool,
        use_globals: bool,
        glob_dim: int,
        glob_noise: float,
        widths: tuple[int, ...],
        head_dropout: float,
        feat_dropout: float,
        point_dropout: float,
        density_noise: float,
        clean_probability: float,
        label_smoothing: float,
        warmup_frac: float,
        chunk_size: int,
        **_,
    ):
        super().__init__()
        if not widths:
            raise ValueError("widths must contain at least one hidden-layer width")

        self.save_hyperparameters()
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.point_dropout = point_dropout
        self.density_noise = density_noise
        self.glob_noise = glob_noise
        self.clean_probability = clean_probability
        self.label_smoothing = label_smoothing
        self.warmup_frac = warmup_frac
        self.chunk_size = chunk_size
        self.use_globals = use_globals
        self.glob_dim = glob_dim
        self.register_buffer("global_mean", torch.zeros(NUM_GLOBAL_FEATURES))
        self.register_buffer("global_std", torch.ones(NUM_GLOBAL_FEATURES))

        self.net = SpectralNet(
            n_shells=n_shells,
            lmax=lmax,
            r_max=r_max,
            n_channels=n_channels,
            n_mix=n_mix,
            bispec_lmax=bispec_lmax,
            triples=triples,
            pow_mode=pow_mode,
            gram=gram,
            in_bn=in_bn,
            mix_bn=mix_bn,
        )

        d_in = self.net.d_in
        if self.use_globals:
            self.global_branch = nn.Sequential(
                nn.BatchNorm1d(NUM_GLOBAL_FEATURES),
                nn.Linear(NUM_GLOBAL_FEATURES, glob_dim),
                nn.GELU(),
            )
            d_in += glob_dim
        else:
            self.global_branch = None

        layers: list[nn.Module] = [
            nn.LayerNorm(d_in) if norm == "layer" else nn.BatchNorm1d(d_in)
        ]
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
        global_values: torch.Tensor | None = None,
    ):
        with torch.autocast(device_type=x.device.type, enabled=False):
            coefficients = sh_coefficients(
                x.float(),
                lmax=self.net.lmax,
                n_shells=self.net.K,
                r_max=self.net.r_max,
                n_channels=self.net.C,
                chunk=self.chunk_size,
            )
            features = self.net(coefficients)
            if self.global_branch is not None:
                globals_ = self.global_branch(global_values)
                features = torch.cat([features, globals_], dim=-1)
        return self.head(features)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """Mask densities for point dropout while retaining the fixed tensor shape."""
        if self.point_dropout <= 0 and self.density_noise <= 0:
            return x
        original = x
        if self.point_dropout > 0:
            keep = (torch.rand_like(x[..., 3]) > self.point_dropout).to(x.dtype)
            x = torch.cat([x[..., :3], (x[..., 3] * keep).unsqueeze(-1)], dim=-1)
        if self.density_noise > 0:
            rho = x[..., 3] * torch.exp(torch.randn_like(x[..., 3]) * self.density_noise)
            x = torch.cat([x[..., :3], rho.unsqueeze(-1)], dim=-1)
        clean = torch.rand(x.shape[0], device=x.device) < self.clean_probability
        return torch.where(clean[:, None, None], original, x)

    def training_step(self, batch, batch_idx):
        x, y, global_batch = batch
        y = y.view(-1)
        augmented = self._augment(x)
        if self.global_branch is not None:
            global_batch = (global_batch - self.global_mean) / self.global_std
            if self.glob_noise > 0:
                global_batch = global_batch + self.glob_noise * torch.randn_like(global_batch)
        logits = self(augmented, global_values=global_batch).float()
        loss = torch.nn.functional.cross_entropy(logits, y, label_smoothing=self.label_smoothing)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("train_acc", (logits.argmax(1) == y).float().mean(), on_step=False, on_epoch=True,
                 batch_size=x.size(0))
        return loss

    def _eval_step(self, batch, prefix: str, recall):
        x, y, global_batch = batch
        y = y.view(-1)
        if self.global_branch is not None:
            global_batch = (global_batch - self.global_mean) / self.global_std
        logits = self(x, global_values=global_batch).float()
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
