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

from src.experiments.ensemble3models.structural_descriptors import (
    SHAPE_DESCRIPTOR_DIM,
    compute_shape_descriptors,
    compute_zernike_descriptors,
    zernike_descriptor_dim,
)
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
            y_idx = (
                batch_indices_cpu.to(self.y.device)
                if self.y.device.type == "cuda"
                else batch_indices_cpu
            )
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


def soft_rank_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Smooth pairwise sigmoid surrogate of true-class rank."""
    num_classes = logits.size(1)
    if num_classes <= 1:
        return logits.new_tensor(0.0)
    targets = targets.view(-1)
    true_logits = logits.gather(1, targets.unsqueeze(1))
    diffs = (logits - true_logits) / max(float(temperature), 1e-4)
    mask = torch.ones_like(diffs, dtype=torch.bool)
    mask.scatter_(1, targets.unsqueeze(1), False)
    pairwise = torch.sigmoid(diffs) * mask.to(diffs.dtype)
    return pairwise.sum(dim=1).mean() / float(num_classes - 1)


def _uncertainty_descriptors(calibrated_logits: torch.Tensor) -> torch.Tensor:
    """Per-backbone entropy, top-1 confidence, and top1-top2 margin: shape (B, 3*M)."""
    num_classes = calibrated_logits.size(-1)
    probs = F.softmax(calibrated_logits, dim=-1)
    log_probs = F.log_softmax(calibrated_logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1) / math.log(max(num_classes, 2))
    top2 = probs.topk(min(2, num_classes), dim=-1).values
    top1 = top2[..., 0]
    margin = top2[..., 0] - top2[..., 1] if top2.size(-1) > 1 else top1
    stats = torch.stack([entropy, top1, margin], dim=-1)
    return stats.permute(1, 0, 2).reshape(calibrated_logits.size(1), -1)


def _make_norm(norm_name: str, dim: int) -> nn.Module:
    if norm_name == "LayerNorm":
        return nn.LayerNorm(dim)
    if norm_name == "BatchNorm1d":
        return nn.BatchNorm1d(dim)
    return nn.Identity()


class ResMLPBlock(nn.Module):
    """Pre-Norm Residual MLP block with optional linear skip projection."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        norm_name: str,
        activation_cls: type[nn.Module],
        dropout: float,
    ) -> None:
        super().__init__()
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
        self.branch = nn.Sequential(
            _make_norm(norm_name, in_dim),
            nn.Linear(in_dim, out_dim),
            activation_cls(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.branch(x)


class SwiGLUBlock(nn.Module):
    """Pre-Norm SwiGLU Gated Residual block with optional linear skip projection."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        norm_name: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
        self.norm = _make_norm(norm_name, in_dim)
        self.w_gate_up = nn.Linear(in_dim, 2 * out_dim)
        self.drop1 = nn.Dropout(dropout)
        self.w_down = nn.Linear(out_dim, out_dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        h = self.drop1(F.silu(gate) * up)
        h = self.drop2(self.w_down(h))
        return self.skip(x) + h


class CrossExpertAttention(nn.Module):
    """Pre-Norm Multi-Head Self-Attention across expert embeddings (and optional structure token)."""

    def __init__(
        self,
        token_dims: list[int],
        attn_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn_dim = int(attn_dim)
        self.num_tokens = len(token_dims)
        self.projections = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.attn_dim))
                for d in token_dims
            ]
        )
        self.norm1 = nn.LayerNorm(self.attn_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.attn_dim,
            num_heads=int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(self.attn_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.attn_dim, self.attn_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.attn_dim * 2, self.attn_dim),
            nn.Dropout(dropout),
        )
        self.out_dim = self.num_tokens * self.attn_dim

    def forward(self, tokens: list[torch.Tensor]) -> torch.Tensor:
        # tokens: list of (B, d_i) -> (B, T, attn_dim)
        projected = torch.stack(
            [proj(tok) for proj, tok in zip(self.projections, tokens)], dim=1
        )
        h = self.norm1(projected)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = projected + attn_out
        x = x + self.ffn(self.norm2(x))
        return x.reshape(x.size(0), -1)


def _build_mlp_stack(
    in_dim: int,
    widths: tuple[int, ...],
    out_dim: int,
    norm_name: str,
    activation_cls: type[nn.Module],
    dropout: float,
    block_type: str = "linear",
) -> nn.Sequential:
    layers: list[nn.Module] = [_make_norm(norm_name, in_dim), nn.Dropout(dropout)]
    previous = in_dim
    for width in widths:
        width = int(width)
        if block_type == "res_mlp":
            layers.append(ResMLPBlock(previous, width, norm_name, activation_cls, dropout))
        elif block_type == "swiglu":
            layers.append(SwiGLUBlock(previous, width, norm_name, dropout))
        else:
            layers.extend(
                [
                    nn.Linear(previous, width),
                    _make_norm(norm_name, width),
                    activation_cls(),
                    nn.Dropout(dropout),
                ]
            )
        previous = width
    layers.append(nn.Linear(previous, out_dim))
    return nn.Sequential(*layers)


class EnsembleHead(nn.Module):
    """Unified ensemble head supporting frozen/unfrozen backbones, calibration,
    PoE fusion, uncertainty-aware MoE, ResMLP/SwiGLU blocks, cross-expert attention,
    and SO(3)-invariant 3D Zernike + molecular shape/RDF branches."""

    def __init__(
        self,
        backbones: Iterable[nn.Module],
        num_classes: int,
        params: dict,
    ) -> None:
        super().__init__()
        self.backbones = nn.ModuleList(list(backbones))
        self.num_models = len(self.backbones)
        self.num_classes = int(num_classes)
        self.params = dict(params)
        self.feature_noise = float(self.params.get("feature_noise", 0.2))
        self.backbone_dropout = float(self.params.get("backbone_dropout", 0.0))
        self.architecture = str(self.params.get("architecture", "stacked_residual"))
        self.head_block_type = str(self.params.get("head_block_type", "linear"))
        self.fusion_temperature = float(self.params.get("fusion_temperature", 1.0))
        self.base_logit_scale = float(self.params.get("base_logit_scale", 1.0))
        self.fusion_space = str(self.params.get("fusion_space", "logits"))
        if self.fusion_space not in ("logits", "log_probs"):
            raise ValueError(
                f"fusion_space must be 'logits' or 'log_probs', got {self.fusion_space!r}"
            )
        self.calibrate_backbones = bool(self.params.get("calibrate_backbones", False))
        self.use_uncertainty_features = bool(
            self.params.get("use_uncertainty_features", False)
            or self.architecture == "calibrated_moe"
        )
        self.use_cross_expert_attn = bool(self.params.get("use_cross_expert_attn", False))
        self.use_zernike_moments = bool(self.params.get("use_zernike_moments", False))
        self.zernike_max_order = int(self.params.get("zernike_max_order", 6))
        self.use_shape_descriptors = bool(self.params.get("use_shape_descriptors", False))

        dropout = float(self.params.get("head_dropout", 0.2))
        act_name = str(self.params.get("activation", "GELU"))
        activation = {"ReLU": nn.ReLU, "GELU": nn.GELU, "SiLU": nn.SiLU}[act_name]
        norm_name = str(self.params.get("normalization", "LayerNorm"))

        # Optional learnable per-backbone & output calibration temperatures.
        if self.calibrate_backbones:
            self.backbone_log_temps = nn.Parameter(torch.zeros(self.num_models))
            self.output_log_temp = nn.Parameter(torch.zeros(1))
        else:
            self.backbone_log_temps = None
            self.output_log_temp = None

        # Optional SO(3)-invariant 3D structural descriptor branches.
        self.zernike_branch: nn.Module | None = None
        zernike_out_dim = 0
        if self.use_zernike_moments:
            z_in = zernike_descriptor_dim(self.zernike_max_order)
            zernike_out_dim = int(self.params.get("zernike_embed_dim", 64))
            self.zernike_branch = nn.Sequential(
                nn.BatchNorm1d(z_in),
                nn.Linear(z_in, zernike_out_dim),
                activation(),
                nn.Dropout(dropout * 0.5),
            )

        self.shape_branch: nn.Module | None = None
        shape_out_dim = 0
        if self.use_shape_descriptors:
            shape_out_dim = int(self.params.get("shape_embed_dim", 64))
            self.shape_branch = nn.Sequential(
                nn.BatchNorm1d(SHAPE_DESCRIPTOR_DIM),
                nn.Linear(SHAPE_DESCRIPTOR_DIM, shape_out_dim),
                activation(),
                nn.Dropout(dropout * 0.5),
            )

        self.backbone_feature_dims = [
            model.net.d_in + (model.glob_dim if model.global_columns else 0)
            for model in self.backbones
        ]
        struct_dim = zernike_out_dim + shape_out_dim

        # Optional Cross-Expert Self-Attention over backbone (+ structural) tokens.
        self.cross_attn: CrossExpertAttention | None = None
        if self.use_cross_expert_attn:
            token_dims = list(self.backbone_feature_dims)
            if struct_dim > 0:
                token_dims.append(struct_dim)
            attn_dim = int(self.params.get("attn_dim", 128))
            attn_heads = int(self.params.get("attn_heads", 4))
            self.cross_attn = CrossExpertAttention(
                token_dims=token_dims,
                attn_dim=attn_dim,
                num_heads=attn_heads,
                dropout=min(dropout, 0.3),
            )
            feature_size = self.cross_attn.out_dim
        else:
            feature_size = sum(self.backbone_feature_dims) + struct_dim

        self.uncertainty_dim = 3 * self.num_models if self.use_uncertainty_features else 0
        head_in_dim = feature_size + self.uncertainty_dim

        self.fusion_weights: nn.Parameter | None = None
        self.gate: nn.Module | None = None
        self.residual: nn.Module | None = None
        self.correction: nn.Module | None = None

        if self.architecture == "weighted_fusion":
            self.fusion_weights = nn.Parameter(
                torch.full((self.num_models,), 1.0 / self.num_models)
            )
            res_in = self.num_classes + self.uncertainty_dim + struct_dim
            self.residual = nn.Sequential(
                nn.Dropout(dropout),
                _make_norm(norm_name, res_in),
                nn.Linear(res_in, self.num_classes),
            )
        elif self.architecture == "gated_attention":
            self.gate = nn.Sequential(
                _make_norm(norm_name, head_in_dim),
                nn.Linear(head_in_dim, self.num_models),
            )
            self.residual = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(head_in_dim, self.num_classes),
            )
        elif self.architecture == "calibrated_moe":
            gate_hidden = int(self.params.get("gate_hidden", 64))
            self.gate = nn.Sequential(
                _make_norm(norm_name, head_in_dim),
                nn.Dropout(dropout),
                nn.Linear(head_in_dim, gate_hidden),
                activation(),
                nn.Linear(gate_hidden, self.num_models),
            )
            widths = tuple(
                self.params.get("hidden_widths", self.params.get("head_widths", (128,)))
            )
            self.correction = _build_mlp_stack(
                head_in_dim,
                widths,
                self.num_classes,
                norm_name,
                activation,
                dropout,
                block_type=self.head_block_type,
            )
        elif self.architecture in ("mlp", "stacked_residual"):
            widths = tuple(
                self.params.get("hidden_widths", self.params.get("head_widths", ()))
            )
            self.correction = _build_mlp_stack(
                head_in_dim,
                widths,
                self.num_classes,
                norm_name,
                activation,
                dropout,
                block_type=self.head_block_type,
            )
        else:
            raise ValueError(
                f"Unknown head architecture {self.architecture!r}; expected one of "
                "stacked_residual, mlp, weighted_fusion, gated_attention, calibrated_moe."
            )

        _zero_init_final_linear(self.residual)
        _zero_init_final_linear(self.correction)

        self.feature_size = feature_size
        self._backbones_trainable = False
        self.set_backbones_trainable(False)

    def head_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for param in (self.fusion_weights, self.backbone_log_temps, self.output_log_temp):
            if param is not None:
                params.append(param)
        for module in (
            self.zernike_branch,
            self.shape_branch,
            self.cross_attn,
            self.gate,
            self.residual,
            self.correction,
        ):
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

    def extract_backbone_outputs(
        self, sources
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor | None]:
        """Run all backbones and optional SO(3)-invariant structural extractors."""
        features, logits = [], []
        grad_enabled = self._backbones_trainable and self.training
        with torch.set_grad_enabled(grad_enabled):
            for model, (x, g) in zip(self.backbones, sources):
                encoded = model.encode_features(x, self._prepare_globals(model, g))
                if not grad_enabled:
                    encoded = encoded.detach()
                features.append(encoded)
                logits.append(model.head(encoded))

        struct_emb: torch.Tensor | None = None
        if self.zernike_branch is not None or self.shape_branch is not None:
            # Use the densest point cloud among the sources (e.g. 2000pts in 500/1000/2000).
            densest_x = max(sources, key=lambda pair: pair[0].shape[1])[0]
            struct_parts = []
            if self.zernike_branch is not None:
                z_raw = compute_zernike_descriptors(
                    densest_x, max_order=self.zernike_max_order
                )
                struct_parts.append(self.zernike_branch(z_raw))
            if self.shape_branch is not None:
                s_raw = compute_shape_descriptors(densest_x)
                struct_parts.append(self.shape_branch(s_raw))
            struct_emb = torch.cat(struct_parts, dim=-1)

        return features, torch.stack(logits, dim=0), struct_emb

    def _apply_backbone_dropout(
        self,
        features: list[torch.Tensor],
        stacked_logits: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor | None]:
        if not (self.training and self.backbone_dropout > 0.0 and self.num_models > 1):
            return features, stacked_logits, None
        bsz = stacked_logits.size(1)
        device = stacked_logits.device
        keep = torch.rand(self.num_models, bsz, device=device) >= self.backbone_dropout
        none_kept = ~keep.any(dim=0)
        if none_kept.any():
            forced = torch.randint(0, self.num_models, (bsz,), device=device)
            keep[forced, torch.arange(bsz, device=device)] |= none_kept
        keep_f = keep.to(stacked_logits.dtype)
        scale = self.num_models / keep_f.sum(dim=0, keepdim=True).clamp_min(1.0)
        masked_features = [
            feat * (keep_f[m] * scale[0]).unsqueeze(-1)
            for m, feat in enumerate(features)
        ]
        return masked_features, stacked_logits, keep_f

    def forward_from_extracted(
        self,
        features: list[torch.Tensor],
        stacked_logits: torch.Tensor,
        struct_emb: torch.Tensor | None = None,
        mix_perm: torch.Tensor | None = None,
        mix_lam: float | None = None,
    ) -> torch.Tensor:
        features, stacked_logits, keep_mask = self._apply_backbone_dropout(
            features, stacked_logits
        )

        if self.backbone_log_temps is not None:
            temps = torch.exp(self.backbone_log_temps.clamp(-2.5, 2.5)).view(-1, 1, 1)
            cal_logits = stacked_logits / temps
        else:
            cal_logits = stacked_logits

        uncertainty = (
            _uncertainty_descriptors(cal_logits)
            if self.use_uncertainty_features
            else None
        )

        if self.fusion_space == "log_probs":
            fused_inputs = F.log_softmax(cal_logits, dim=-1)
        else:
            fused_inputs = cal_logits

        if self.cross_attn is not None:
            tokens = list(features)
            if struct_emb is not None:
                tokens.append(struct_emb)
            combined_features = self.cross_attn(tokens)
        else:
            parts = list(features)
            if struct_emb is not None:
                parts.append(struct_emb)
            combined_features = torch.cat(parts, dim=-1)

        if self.training and self.feature_noise > 0:
            std = combined_features.std(dim=0, keepdim=True)
            combined_features = combined_features + (
                self.feature_noise * std * torch.randn_like(combined_features)
            )

        if mix_perm is not None and mix_lam is not None:
            combined_features = (
                mix_lam * combined_features + (1.0 - mix_lam) * combined_features[mix_perm]
            )
            fused_inputs = (
                mix_lam * fused_inputs + (1.0 - mix_lam) * fused_inputs[:, mix_perm, :]
            )
            if uncertainty is not None:
                uncertainty = mix_lam * uncertainty + (1.0 - mix_lam) * uncertainty[mix_perm]
            if struct_emb is not None:
                struct_emb = mix_lam * struct_emb + (1.0 - mix_lam) * struct_emb[mix_perm]

        head_input = (
            torch.cat([combined_features, uncertainty], dim=-1)
            if uncertainty is not None
            else combined_features
        )

        if self.architecture == "weighted_fusion":
            assert self.fusion_weights is not None and self.residual is not None
            weights = torch.softmax(self.fusion_weights / self.fusion_temperature, dim=0)
            if keep_mask is not None:
                w = weights.unsqueeze(1) * keep_mask
                w = w / w.sum(dim=0, keepdim=True).clamp_min(1e-8)
                base = torch.einsum("mb,mbc->bc", w, fused_inputs) * self.base_logit_scale
            else:
                base = torch.einsum("m,mbc->bc", weights, fused_inputs) * self.base_logit_scale
            res_parts = [base]
            if uncertainty is not None:
                res_parts.append(uncertainty)
            if struct_emb is not None:
                res_parts.append(struct_emb)
            out = base + self.residual(torch.cat(res_parts, dim=-1))
        elif self.architecture == "gated_attention":
            assert self.gate is not None and self.residual is not None
            gate_logits = self.gate(head_input) / self.fusion_temperature
            if keep_mask is not None:
                gate_logits = gate_logits.masked_fill(keep_mask.t() == 0, -1e9)
            gates = torch.softmax(gate_logits, dim=-1)
            base = torch.einsum("bm,mbc->bc", gates, fused_inputs) * self.base_logit_scale
            out = base + self.residual(head_input)
        elif self.architecture == "calibrated_moe":
            assert self.gate is not None and self.correction is not None
            gate_logits = self.gate(head_input) / self.fusion_temperature
            if keep_mask is not None:
                gate_logits = gate_logits.masked_fill(keep_mask.t() == 0, -1e9)
            gates = torch.softmax(gate_logits, dim=-1)
            base = torch.einsum("bm,mbc->bc", gates, fused_inputs) * self.base_logit_scale
            out = base + self.correction(head_input)
        else:
            assert self.correction is not None
            if keep_mask is not None:
                w = keep_mask / keep_mask.sum(dim=0, keepdim=True).clamp_min(1e-8)
                base = torch.einsum("mb,mbc->bc", w, fused_inputs) * self.base_logit_scale
            else:
                base = fused_inputs.mean(0) * self.base_logit_scale
            out = base + self.correction(head_input)

        if self.output_log_temp is not None:
            out = out / torch.exp(self.output_log_temp.clamp(-2.5, 2.5))
        return out

    def forward(self, sources):
        features, stacked_logits, struct_emb = self.extract_backbone_outputs(sources)
        return self.forward_from_extracted(features, stacked_logits, struct_emb=struct_emb)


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
        self.soft_rank_weight = float(self.params.get("soft_rank_weight", 0.0))
        self.soft_rank_temp = float(self.params.get("soft_rank_temp", 1.0))
        self.mixup_alpha = float(self.params.get("mixup_alpha", 0.0))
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
        if self.trainer and self.trainer.optimizers and not self.trainer.sanity_checking:
            self.epoch_lrs.append(float(self.trainer.optimizers[0].param_groups[0]["lr"]))

    def forward(self, batch):
        sources, _ = batch
        return self.head(sources)

    def _training_objective(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = self.loss_fn(logits, y)
        if self.soft_rank_weight > 0.0:
            loss = loss + self.soft_rank_weight * soft_rank_loss(
                logits, y, temperature=self.soft_rank_temp
            )
        return loss

    def training_step(self, batch, batch_idx):
        sources, y = batch
        y = y.view(-1)
        if self.mixup_alpha > 0.0 and y.size(0) > 1:
            lam = float(
                torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample().item()
            )
            perm = torch.randperm(y.size(0), device="cpu").to(y.device)
            features, stacked_logits, struct_emb = self.head.extract_backbone_outputs(sources)
            logits = self.head.forward_from_extracted(
                features,
                stacked_logits,
                struct_emb=struct_emb,
                mix_perm=perm,
                mix_lam=lam,
            )
            loss = lam * self._training_objective(logits, y) + (
                1.0 - lam
            ) * self._training_objective(logits, y[perm])
        else:
            logits = self(batch)
            loss = self._training_objective(logits, y)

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
