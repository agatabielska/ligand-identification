"""The single configurable Lightning model for the retained spectral protocols."""

import math

import pytorch_lightning as pl
import torch
import torch.nn as nn

from src.utils.losses import build_loss
from src.models.e3nn.features import sh_coefficients
from src.models.e3nn.spectral_net import SpectralNet
from src.utils.metrics import compute_epoch_metrics


# Indices of the 12 optional scalar features used by the global branch.
# The groups let the configuration select all, geometry-only, count-only, or no scalars.
GLOBAL_FEATURE_INDICES = {
    "none": (),
    "all": tuple(range(11)),
    "geom": tuple(range(2, 11)),
    "count": (0, 1),
}


class ConfigurableSpectralModel(pl.LightningModule):
    """Raw point-cloud Lightning model with all spectral choices in its config."""

    def __init__(
        self,
        num_classes: int,
        learning_rate: float = 3e-3,
        weight_decay: float = 5e-2,
        n_shells: int = 4,
        lmax: int = 6,
        r_max: float = 1.0,
        n_channels: int = 2,
        n_mix: int = 32,
        pow_mode: str = "triu",
        gram: str = "none",
        triples: str = "nonzero",
        bispec_lmax: int = 6,
        reflection_equivariant: bool = True,
        norm: str = "batch",
        in_bn: bool = False,
        mix_bn: bool = True,
        use_globals: str = "all",
        spatial_noise: float = 0.0,
        glob_dim: int = 64,
        glob_noise: float = 0.0,
        widths: tuple[int, ...] = (512, 256),
        head_dropout: float = 0.2,
        feat_dropout: float = 0.0,
        point_dropout: float = 0.1,
        density_noise: float = 0.0,
        clean_probability: float = 0.125,
        label_smoothing: float = 0.05,
        loss_cfg: dict | None = None,
        warmup_frac: float = 0.03,
        chunk_size: int = 128,
        **_,
    ):
        super().__init__()
        if use_globals not in GLOBAL_FEATURE_INDICES:
            raise ValueError(
                f"use_globals must be one of {tuple(GLOBAL_FEATURE_INDICES)}, got {use_globals!r}"
            )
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
        self.loss_cfg = loss_cfg
        self.warmup_frac = warmup_frac
        self.chunk_size = chunk_size
        self.use_globals = use_globals
        self.spatial_noise = spatial_noise
        self.global_columns = GLOBAL_FEATURE_INDICES[use_globals]
        self.glob_dim = glob_dim
        self.register_buffer("log_prior", torch.zeros(num_classes))
        self.register_buffer("global_mean", torch.zeros(12))
        self.register_buffer("global_std", torch.ones(12))
        self.loss_fn = build_loss(
            loss_cfg,
            torch.ones(num_classes, dtype=torch.long),
            self.log_prior,
        )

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
            norm=norm,
            in_bn=in_bn,
            mix_bn=mix_bn,
            reflection_equivariant=reflection_equivariant,
        )

        d_in = self.net.d_in
        if self.global_columns:
            self.global_branch = nn.Sequential(
                nn.BatchNorm1d(len(self.global_columns)),
                nn.Linear(len(self.global_columns), glob_dim),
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
        self._val_logits: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self._test_logits: list[torch.Tensor] = []
        self._test_targets: list[torch.Tensor] = []

    def set_class_counts(self, counts: torch.Tensor):
        prior = (counts.float() + 1.0) / (counts.sum() + len(counts))
        self.log_prior.copy_(prior.log().to(self.log_prior.device))
        self.loss_fn = build_loss(self.loss_cfg, counts, self.log_prior)

    def forward(
        self,
        x: torch.Tensor,
        global_values: torch.Tensor | None = None,
    ):
        return self.head(self.encode_features(x, global_values))

    def encode_features(
        self,
        x: torch.Tensor,
        global_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        return features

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
        if self.spatial_noise > 0:
            coords_noise = torch.randn_like(x[..., :3]) * self.spatial_noise
            x = torch.cat([x[..., :3] + coords_noise, x[..., 3:]], dim=-1)
        return torch.where(clean[:, None, None], original, x)

    def training_step(self, batch, batch_idx):
        x, y, global_batch = batch
        y = y.view(-1)
        augmented = self._augment(x)
        if self.global_branch is not None:
            global_batch = (global_batch - self.global_mean) / self.global_std
            global_batch = global_batch[:, self.global_columns]
            if self.glob_noise > 0:
                global_batch = global_batch + self.glob_noise * torch.randn_like(global_batch)
        logits = self(augmented, global_values=global_batch).float()
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("train_acc", (logits.argmax(1) == y).float().mean(), on_step=False, on_epoch=True,
                 batch_size=x.size(0))
        return loss

    def _eval_forward(self, batch):
        x, y, global_batch = batch
        y = y.view(-1)
        if self.global_branch is not None:
            global_batch = (global_batch - self.global_mean) / self.global_std
            global_batch = global_batch[:, self.global_columns]
        logits = self(x, global_values=global_batch).float()
        return logits, y

    def _log_epoch_eval(
        self,
        logits_list: list[torch.Tensor],
        targets_list: list[torch.Tensor],
        prefix: str,
    ) -> None:
        if not logits_list:
            return
        logits = torch.cat(logits_list, dim=0).to(self.device)
        targets = torch.cat(targets_list, dim=0).to(self.device)
        metrics = compute_epoch_metrics(logits, targets, self.num_classes)
        train_loss_val = self.loss_fn(logits, targets)
        for name, value in metrics.items():
            self.log(f"{prefix}_{name}", value, on_step=False, on_epoch=True, prog_bar=(name in ("loss", "acc")))
        self.log(f"{prefix}_train_loss_fn", train_loss_val, on_step=False, on_epoch=True)

    def on_validation_epoch_start(self):
        self._val_logits.clear()
        self._val_targets.clear()

    def validation_step(self, batch, batch_idx):
        logits, y = self._eval_forward(batch)
        self._val_logits.append(logits.detach().cpu())
        self._val_targets.append(y.detach().cpu())

    def on_validation_epoch_end(self):
        self._log_epoch_eval(self._val_logits, self._val_targets, "val")
        self._val_logits.clear()
        self._val_targets.clear()

    def on_test_epoch_start(self):
        self._test_logits.clear()
        self._test_targets.clear()

    def test_step(self, batch, batch_idx):
        logits, y = self._eval_forward(batch)
        self._test_logits.append(logits.detach().cpu())
        self._test_targets.append(y.detach().cpu())

    def on_test_epoch_end(self):
        self._log_epoch_eval(self._test_logits, self._test_targets, "test")
        self._test_logits.clear()
        self._test_targets.clear()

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
