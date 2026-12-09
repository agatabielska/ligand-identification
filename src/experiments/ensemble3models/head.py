"""Shared ensemble head architecture, loader, callbacks, and evaluation utilities."""

from __future__ import annotations

from src.utils.set_seed import set_seed  # noqa: F401 - ensure CUBLAS_WORKSPACE_CONFIG before CUDA init

import math
from typing import Iterable

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping

from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.utils.losses import build_loss
from src.utils.metrics import compute_epoch_metrics


class DelayedEarlyStopping(EarlyStopping):
    """EarlyStopping that begins counting patience at ``start_epoch``."""

    def __init__(self, start_epoch: int, **kw) -> None:
        super().__init__(**kw)
        self.start_epoch = max(0, int(start_epoch))

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        if trainer.current_epoch == self.start_epoch:
            self.wait_count = 0
            self.stopped_epoch = 0
            initial_score = torch.inf if self.mode == "min" else -torch.inf
            self.best_score = torch.tensor(initial_score, device=pl_module.device)

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        if trainer.current_epoch >= self.start_epoch:
            super().on_validation_end(trainer, pl_module)


class SynchronizedEnsembleLoader:
    """Batch aligned samples from one spectral loader per backbone source."""

    def __init__(self, loaders, shuffle: bool, seed: int = 42) -> None:
        self.loaders = loaders
        self.shuffle = shuffle
        sizes = [len(loader.y) for loader in loaders]
        if len(set(sizes)) != 1:
            raise ValueError(f"Ensemble data sources have different sample counts: {sizes}")
        labels = loaders[0].y.view(-1)
        if any(not torch.equal(labels, loader.y.view(-1)) for loader in loaders[1:]):
            raise ValueError("Ensemble data sources must have identical label ordering.")
        self.y = labels
        self.batch_size = int(loaders[0].batch_size)
        self.num_classes = getattr(
            loaders[0],
            "num_classes",
            int(labels.max().item()) + 1 if labels.numel() else 0,
        )
        self.loader_devices = [
            getattr(loader, "device", loader.x.device) for loader in loaders
        ]
        self.loader_on_gpu = [
            getattr(loader, "on_gpu", loader.x.device.type == "cuda")
            for loader in loaders
        ]
        self.device = self.loader_devices[0]
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self._drop_last = self.shuffle and (len(self.y) % self.batch_size == 1)

    def __len__(self) -> int:
        if self._drop_last:
            return len(self.y) // self.batch_size
        return math.ceil(len(self.y) / self.batch_size)

    def __iter__(self):
        count = len(self.y)
        indices = (
            torch.randperm(count, generator=self.generator)
            if self.shuffle
            else torch.arange(count)
        )
        n_batches = len(self)
        for batch_idx in range(n_batches):
            start = batch_idx * self.batch_size
            batch_indices_cpu = indices[start : start + self.batch_size]
            sources = []
            for loader, device, on_gpu in zip(
                self.loaders, self.loader_devices, self.loader_on_gpu
            ):
                idx = batch_indices_cpu.to(device) if on_gpu else batch_indices_cpu
                x = loader.x[idx]
                g = loader.g[idx] if loader.g is not None else None
                if not on_gpu:
                    x = x.to(device, non_blocking=True)
                    g = g.to(device, non_blocking=True) if g is not None else None
                sources.append((x, g))
            y_idx = batch_indices_cpu.to(self.y.device) if self.y.device.type == "cuda" else batch_indices_cpu
            yield tuple(sources), self.y[y_idx].to(self.device)


def _zero_init_final_linear(module: nn.Module | None) -> None:
    """Zero-initialize only the final Linear output layer so residual starts at 0
    while hidden layers still receive non-zero gradients."""
    if module is None:
        return
    if isinstance(module, nn.Linear):
        nn.init.zeros_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
        return
    last_linear = None
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            last_linear = sub
    if last_linear is not None:
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)


class EnsembleHead(nn.Module):
    """Unified ensemble head supporting frozen and unfrozen backbones."""

    def __init__(
        self,
        backbones: Iterable[nn.Module],
        num_classes: int,
        params: dict,
    ) -> None:
        super().__init__()
        self.backbones = nn.ModuleList(list(backbones))
        self.num_classes = int(num_classes)
        self.params = dict(params)
        self.feature_noise = float(self.params.get("feature_noise", 0.2))
        self.architecture = str(self.params.get("architecture", "stacked_residual"))
        self.fusion_temperature = float(self.params.get("fusion_temperature", 1.0))
        self.base_logit_scale = float(self.params.get("base_logit_scale", 1.0))

        feature_size = sum(
            model.net.d_in + (model.glob_dim if model.global_columns else 0)
            for model in self.backbones
        )
        dropout = float(self.params.get("head_dropout", 0.2))
        act_name = str(self.params.get("activation", "GELU"))
        activation = {"ReLU": nn.ReLU, "GELU": nn.GELU, "SiLU": nn.SiLU}[act_name]
        norm_name = str(self.params.get("normalization", "LayerNorm"))

        def make_norm(dim: int) -> nn.Module:
            if norm_name == "LayerNorm":
                return nn.LayerNorm(dim)
            if norm_name == "BatchNorm1d":
                return nn.BatchNorm1d(dim)
            return nn.Identity()

        self.fusion_weights: nn.Parameter | None = None
        self.gate: nn.Module | None = None
        self.residual: nn.Module | None = None
        self.correction: nn.Module | None = None

        if self.architecture == "weighted_fusion":
            self.fusion_weights = nn.Parameter(
                torch.full((len(self.backbones),), 1.0 / len(self.backbones))
            )
            self.residual = nn.Sequential(
                nn.Dropout(dropout),
                make_norm(self.num_classes),
                nn.Linear(self.num_classes, self.num_classes),
            )
        elif self.architecture == "gated_attention":
            self.gate = nn.Sequential(
                make_norm(feature_size),
                nn.Linear(feature_size, len(self.backbones)),
            )
            self.residual = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feature_size, self.num_classes),
            )
        elif self.architecture in ("mlp", "stacked_residual"):
            widths = tuple(
                self.params.get("hidden_widths", self.params.get("head_widths", ()))
            )
            layers: list[nn.Module] = [make_norm(feature_size), nn.Dropout(dropout)]
            previous = feature_size
            for width in widths:
                width = int(width)
                layers.extend(
                    [
                        nn.Linear(previous, width),
                        make_norm(width),
                        activation(),
                        nn.Dropout(dropout),
                    ]
                )
                previous = width
            layers.append(nn.Linear(previous, self.num_classes))
            self.correction = nn.Sequential(*layers)
        else:
            raise ValueError(
                f"Unknown head architecture {self.architecture!r}; expected one of "
                "stacked_residual, mlp, weighted_fusion, gated_attention."
            )

        _zero_init_final_linear(self.residual)
        _zero_init_final_linear(self.correction)

        self.feature_size = feature_size
        self._backbones_trainable = False
        self.set_backbones_trainable(False)

    def head_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        if self.fusion_weights is not None:
            params.append(self.fusion_weights)
        for module in (self.gate, self.residual, self.correction):
            if module is not None:
                params.extend(module.parameters())
        return params

    def set_backbones_trainable(self, trainable: bool) -> None:
        self._backbones_trainable = bool(trainable)
        for backbone in self.backbones:
            for p in backbone.parameters():
                p.requires_grad = self._backbones_trainable
            backbone.train(self._backbones_trainable and self.training)

    @staticmethod
    def _prepare_globals(model: ConfigurableSpectralModel, values):
        if model.global_branch is None:
            return None
        values = (values - model.global_mean) / model.global_std
        return values[:, model.global_columns]

    def forward(self, sources):
        features, logits = [], []
        grad_enabled = self._backbones_trainable and self.training
        with torch.set_grad_enabled(grad_enabled):
            for model, (x, g) in zip(self.backbones, sources):
                encoded = model.encode_features(x, self._prepare_globals(model, g))
                if not grad_enabled:
                    encoded = encoded.detach()
                features.append(encoded)
                logits.append(model.head(encoded))

        concat_features = torch.cat(features, dim=-1)
        stacked_logits = torch.stack(logits)
        if self.training and self.feature_noise > 0:
            std = concat_features.std(dim=0, keepdim=True)
            concat_features = concat_features + (
                self.feature_noise * std * torch.randn_like(concat_features)
            )

        if self.architecture == "weighted_fusion":
            assert self.fusion_weights is not None and self.residual is not None
            weights = torch.softmax(self.fusion_weights / self.fusion_temperature, dim=0)
            base = torch.einsum("m,mbc->bc", weights, stacked_logits) * self.base_logit_scale
            return base + self.residual(base)

        if self.architecture == "gated_attention":
            assert self.gate is not None and self.residual is not None
            gates = torch.softmax(self.gate(concat_features), dim=-1)
            base = torch.einsum("bm,mbc->bc", gates, stacked_logits) * self.base_logit_scale
            return base + self.residual(concat_features)

        assert self.correction is not None
        return stacked_logits.mean(0) * self.base_logit_scale + self.correction(concat_features)


class EnsembleHeadModule(pl.LightningModule):
    """LightningModule wrapping EnsembleHead with unfreezing, full metrics, and LR replay."""

    def __init__(
        self,
        backbones,
        num_classes: int,
        params: dict,
        class_counts,
        loss_cfg: dict | None = None,
        use_validation_scheduler: bool = True,
        lr_schedule_replay: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.params = dict(params)
        self.num_classes = int(num_classes)
        self.use_validation_scheduler = use_validation_scheduler
        self.lr_schedule_replay = list(lr_schedule_replay) if lr_schedule_replay else None
        self.learning_rate = float(self.params["learning_rate"])
        self.weight_decay = float(self.params["weight_decay"])
        self.backbone_lr_scale = float(self.params.get("backbone_lr_scale", 0.1))
        raw_unfreeze = self.params.get("unfreeze_epoch")
        self.unfreeze_epoch: int | None = (
            None if raw_unfreeze is None else int(raw_unfreeze)
        )

        self.head = EnsembleHead(backbones, self.num_classes, self.params)
        counts = torch.as_tensor(class_counts, dtype=torch.long)
        prior = (counts.float() + 1.0) / (counts.sum() + len(counts))
        self.register_buffer("log_prior", prior.log())

        if loss_cfg is not None:
            self.loss_fn = build_loss(loss_cfg, counts, self.log_prior)
        else:
            class_weighting = str(self.params.get("class_weighting", "none"))
            if class_weighting == "inverse":
                class_weights = 1.0 / counts.clamp_min(1).float()
            elif class_weighting == "inverse_sqrt":
                class_weights = 1.0 / counts.clamp_min(1).float().sqrt()
            else:
                class_weights = None
            if class_weights is not None:
                class_weights = class_weights / class_weights.mean()
            self.loss_fn = nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=float(self.params.get("label_smoothing", 0.0)),
            )

        self.save_hyperparameters(ignore=["backbones", "class_counts", "loss_cfg"])
        self._val_logits: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self._test_logits: list[torch.Tensor] = []
        self._test_targets: list[torch.Tensor] = []
        self.epoch_lrs: list[float] = []

    def _should_unfreeze(self) -> bool:
        return self.unfreeze_epoch is not None and self.current_epoch >= self.unfreeze_epoch

    def on_train_epoch_start(self) -> None:
        self.head.set_backbones_trainable(self._should_unfreeze())

    def on_train_epoch_end(self) -> None:
        if self.trainer and self.trainer.optimizers and not self.trainer.sanity_checking:
            self.epoch_lrs.append(float(self.trainer.optimizers[0].param_groups[0]["lr"]))

    def forward(self, batch):
        sources, _ = batch
        return self.head(sources)

    def training_step(self, batch, batch_idx):
        _, y = batch
        y = y.view(-1)
        logits = self(batch)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=y.size(0))
        self.log(
            "train_acc",
            (logits.argmax(1) == y).float().mean(),
            on_step=False,
            on_epoch=True,
            batch_size=y.size(0),
        )
        return loss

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
            self.log(
                f"{prefix}_{name}",
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=(name in ("loss", "acc")),
            )
        self.log(f"{prefix}_train_loss_fn", train_loss_val, on_step=False, on_epoch=True)

    def on_validation_epoch_start(self) -> None:
        self._val_logits.clear()
        self._val_targets.clear()

    def validation_step(self, batch, batch_idx):
        _, y = batch
        logits = self(batch)
        self._val_logits.append(logits.detach().float().cpu())
        self._val_targets.append(y.view(-1).detach().cpu())

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_eval(self._val_logits, self._val_targets, "val")
        self._val_logits.clear()
        self._val_targets.clear()

    def on_test_epoch_start(self) -> None:
        self._test_logits.clear()
        self._test_targets.clear()

    def test_step(self, batch, batch_idx):
        _, y = batch
        logits = self(batch)
        self._test_logits.append(logits.detach().float().cpu())
        self._test_targets.append(y.view(-1).detach().cpu())

    def on_test_epoch_end(self) -> None:
        if not self._test_logits:
            raise RuntimeError("Cannot compute final test metrics: the test loader is empty.")
        self._log_epoch_eval(self._test_logits, self._test_targets, "test")
        self._test_logits.clear()
        self._test_targets.clear()

    def configure_optimizers(self):
        param_groups = [
            {"params": self.head.head_parameters(), "lr": self.learning_rate},
            {
                "params": list(self.head.backbones.parameters()),
                "lr": self.learning_rate * self.backbone_lr_scale,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        if self.lr_schedule_replay:
            base_lr = max(self.learning_rate, 1e-12)
            lrs = self.lr_schedule_replay

            def replay_factor(epoch: int) -> float:
                idx = min(max(epoch, 0), len(lrs) - 1)
                return float(lrs[idx]) / base_lr

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=replay_factor)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
            }

        scheduler_name = str(self.params.get("scheduler", "ReduceLROnPlateau"))
        if scheduler_name == "CosineAnnealingLR" or not self.use_validation_scheduler:
            t_max = max(1, int(self.params.get("epochs", 50)))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
            }

        patience = int(self.params.get("scheduler_patience", 2))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=patience
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
            },
        }


@torch.no_grad()
def evaluate_zero_head_ensemble(
    backbones: Iterable[ConfigurableSpectralModel],
    loader: SynchronizedEnsembleLoader,
    num_classes: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate simple mean-logit ensemble of frozen backbones (zero-head baseline)."""
    models = list(backbones)
    for m in models:
        m.eval()

    all_logits = []
    all_targets = []
    for sources, y in loader:
        per_model = []
        for model, (x, g) in zip(models, sources):
            encoded = model.encode_features(x, EnsembleHead._prepare_globals(model, g))
            per_model.append(model.head(encoded))
        mean_logits = torch.stack(per_model, dim=0).mean(dim=0)
        all_logits.append(mean_logits.float().cpu())
        all_targets.append(y.view(-1).cpu())

    logits = torch.cat(all_logits, dim=0).to(device)
    targets = torch.cat(all_targets, dim=0).to(device)
    metrics = compute_epoch_metrics(logits, targets, num_classes)
    return {k: float(v.detach().cpu()) for k, v in metrics.items()}
