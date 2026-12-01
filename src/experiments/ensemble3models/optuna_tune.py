"""Optuna head tuning and train+val retraining for experiment8-optimized-7."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
from typing import Iterable

import optuna
import pytorch_lightning as pl
import torch
import torch.nn as nn
import wandb
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.experiments.ensemble3models.train_3_models import build_config, select_experiment
from src.experiments.ensemble3models.train_head import SynchronizedEnsembleLoader
from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.models.e3nn.ensemble import best_ckpt, load_model
from src.pipeline.data_loader import build_data, validate_data_dir
from src.scripts.hpo import merge_loaders
from src.scripts.train import build_spectral_training
from src.utils.set_seed import set_seed


ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).with_name("config.yaml")
BASE_RUN_PATHS = (
    "agata-bielska/ligand-identification-ensembles/3u1p3vmx",
    "agata-bielska/ligand-identification-ensembles/hnlzk2r2",
    "agata-bielska/ligand-identification-ensembles/and803iv",
)
WANDB_BASE_URL = "https://api.wandb.ai"


def _configure_wandb(base_url: str | None = None) -> str:
    """Select a W&B host and authenticate using the configured API key."""
    selected_url = base_url or os.environ.get("WANDB_BASE_URL") or WANDB_BASE_URL
    os.environ["WANDB_BASE_URL"] = selected_url
    wandb.login(
        key=os.environ.get("WANDB_API_KEY"),
        host=selected_url,
        relogin=False,
        anonymous="never",
    )
    return selected_url


class EnsembleHead(nn.Module):
    def __init__(
        self,
        backbones: Iterable[nn.Module],
        num_classes: int,
        params: dict,
    ) -> None:
        super().__init__()
        self.backbones = nn.ModuleList(list(backbones))
        self.num_classes = num_classes
        self.params = params
        self.feature_noise = float(params["feature_noise"])
        feature_size = sum(
            model.net.d_in + (model.glob_dim if model.global_columns else 0)
            for model in self.backbones
        )
        dropout = float(params["head_dropout"])
        activation = {"ReLU": nn.ReLU, "GELU": nn.GELU, "SiLU": nn.SiLU}[params["activation"]]
        norm_name = params["normalization"]

        def norm(dim: int) -> nn.Module:
            if norm_name == "LayerNorm":
                return nn.LayerNorm(dim)
            if norm_name == "BatchNorm1d":
                return nn.BatchNorm1d(dim)
            return nn.Identity()

        kind = params["architecture"]
        if kind == "weighted_fusion":
            self.fusion_weights = nn.Parameter(torch.full((len(self.backbones),), 1.0 / len(self.backbones)))
            self.residual = nn.Sequential(
                nn.Dropout(dropout),
                norm(num_classes),
                nn.Linear(num_classes, num_classes),
            )
            self.correction = None
            head_out = num_classes
        elif kind == "gated_attention":
            gate_input = feature_size
            self.gate = nn.Sequential(
                norm(gate_input),
                nn.Linear(gate_input, len(self.backbones)),
            )
            self.residual = nn.Linear(feature_size, num_classes)
            self.correction = None
            head_out = num_classes
        else:
            layers: list[nn.Module] = [nn.Dropout(dropout), norm(feature_size)]
            previous = feature_size
            widths = tuple(params["hidden_widths"])
            for width in widths:
                layers.extend([nn.Linear(previous, width), norm(width), activation(), nn.Dropout(dropout)])
                previous = width
            layers.append(nn.Linear(previous, num_classes))
            self.correction = nn.Sequential(*layers)
            self.residual = None
            head_out = num_classes

        for module in (self.residual, self.correction):
            if module is not None:
                for name, value in module.named_parameters() if hasattr(module, "named_parameters") else []:
                    if "weight" in name and value.dim() == 2:
                        nn.init.zeros_(value)
                    if "bias" in name:
                        nn.init.zeros_(value)

        self.feature_size = feature_size
        self.head_out = head_out
        self._freeze_backbones()

    def _freeze_backbones(self) -> None:
        for backbone in self.backbones:
            backbone.requires_grad_(False)
            backbone.eval()

    @staticmethod
    def _prepare_globals(model: ConfigurableSpectralModel, values):
        if model.global_branch is None:
            return None
        values = (values - model.global_mean) / model.global_std
        return values[:, model.global_columns]

    def forward(self, sources):
        features, logits = [], []
        with torch.no_grad():
            for model, (x, g) in zip(self.backbones, sources):
                encoded = model.encode_features(x, self._prepare_globals(model, g))
                features.append(encoded)
                logits.append(model.head(encoded))
        features = torch.cat(features, dim=-1)
        logits = torch.stack(logits)
        if self.training and self.feature_noise > 0:
            features = features + self.feature_noise * features.std(
                dim=0, keepdim=True
            ) * torch.randn_like(features)

        kind = self.params["architecture"]
        temperature = float(self.params["fusion_temperature"])
        base_scale = float(self.params["base_logit_scale"])
        if kind == "weighted_fusion":
            weights = torch.softmax(self.fusion_weights / temperature, dim=0)
            base = torch.einsum("m,mbc->bc", weights, logits) * base_scale
            return base + self.residual(base)
        if kind == "gated_attention":
            gates = torch.softmax(self.gate(features), dim=-1)
            base = torch.einsum("bm,mbc->bc", gates, logits) * base_scale
            return base + self.residual(features)
        return logits.mean(0) * base_scale + self.correction(features)


class EnsembleHeadModule(pl.LightningModule):
    def __init__(
        self,
        backbones,
        num_classes,
        params,
        class_counts,
        use_validation_scheduler: bool = True,
    ) -> None:
        super().__init__()
        self.head = EnsembleHead(backbones, num_classes, params)
        self.num_classes = num_classes
        self.use_validation_scheduler = use_validation_scheduler
        counts = torch.as_tensor(class_counts, dtype=torch.long)
        prior = (counts.float() + 1.0) / (counts.sum() + len(counts))
        self.register_buffer("log_prior", prior.log())
        self.params = params
        self.save_hyperparameters(ignore=["backbones", "class_counts"])
        if params["class_weighting"] == "inverse":
            class_weights = 1.0 / counts.clamp_min(1)
        elif params["class_weighting"] == "inverse_sqrt":
            class_weights = 1.0 / counts.clamp_min(1).float().sqrt()
        else:
            class_weights = None
        if class_weights is not None:
            class_weights = class_weights / class_weights.mean()
        self.loss_fn = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=float(params["label_smoothing"]),
        )
        self._test_logits: list[torch.Tensor] = []
        self._test_targets: list[torch.Tensor] = []

    def forward(self, batch):
        sources, _ = batch
        return self.head(sources)

    def _step(self, batch, prefix):
        _, y = batch
        y = y.view(-1)
        logits = self(batch)
        loss = self.loss_fn(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        pred = logits.argmax(1)
        recalls = []
        for cls in range(self.num_classes):
            mask = y == cls
            recalls.append((pred[mask] == cls).float().mean() if mask.any() else pred.new_tensor(0.0))
        recall = torch.stack(recalls).mean()
        self.log(f"{prefix}_loss", loss, on_step=False, on_epoch=True, batch_size=y.size(0))
        self.log(f"{prefix}_acc", acc, on_step=False, on_epoch=True, batch_size=y.size(0))
        self.log(f"{prefix}_macro_recall", recall, on_step=False, on_epoch=True, batch_size=y.size(0))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        _, y = batch
        y = y.view(-1)
        logits = self(batch)
        loss = self.loss_fn(logits, y)
        self._test_logits.append(logits.detach().float().cpu())
        self._test_targets.append(y.detach().cpu())
        return loss

    def on_test_epoch_start(self):
        self._test_logits.clear()
        self._test_targets.clear()

    def on_test_epoch_end(self):
        if not self._test_logits:
            raise RuntimeError("Cannot compute final test metrics: the test loader is empty.")

        logits = torch.cat(self._test_logits).to(self.device)
        targets = torch.cat(self._test_targets).to(self.device)
        predictions = logits.argmax(dim=1)
        probabilities = torch.softmax(logits, dim=1)
        class_counts = torch.bincount(targets, minlength=self.num_classes)
        correct_counts = torch.bincount(
            targets[predictions == targets], minlength=self.num_classes
        )
        class_recall = correct_counts.float() / class_counts.clamp_min(1)
        ranks = (
            logits.argsort(dim=1, descending=True) == targets.unsqueeze(1)
        ).to(torch.int64).argmax(dim=1) + 1
        top_k = min(10, self.num_classes)
        top10_correct = (
            logits.topk(top_k, dim=1).indices == targets.unsqueeze(1)
        ).any(dim=1)
        brier_score = (
            probabilities - nn.functional.one_hot(targets, self.num_classes).float()
        ).square().sum(dim=1).mean()
        metrics = {
            "test_loss": self.loss_fn(logits, targets),
            "test_acc": (predictions == targets).float().mean(),
            "test_brier_score": brier_score,
            "test_macro_recall": class_recall.mean(),
            "test_mean_rank": ranks.float().mean(),
            "top10_acc": top10_correct.float().mean(),
        }
        for name, value in metrics.items():
            self.log(name, value, on_step=False, on_epoch=True, sync_dist=True)
        self._test_logits.clear()
        self._test_targets.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.head.parameters(),
            lr=float(self.params["learning_rate"]),
            weight_decay=float(self.params["weight_decay"]),
        )
        if (
            self.params["scheduler"] == "CosineAnnealingLR"
            or not self.use_validation_scheduler
        ):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=int(self.params["epochs"])
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
            },
        }


class ReportValidationAcc(pl.Callback):
    def __init__(self, trial: optuna.Trial) -> None:
        super().__init__()
        self.trial = trial

    def on_validation_end(self, trainer, pl_module):
        value = trainer.callback_metrics.get("val_acc")
        if value is not None:
            trial_value = float(value.detach().cpu())
            self.trial.report(trial_value, step=trainer.current_epoch)
            if self.trial.should_prune():
                raise optuna.exceptions.TrialPruned()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--study-name", default="optimize_head_ensemble")
    parser.add_argument("--wandb-project", default="ligand-identification-ensemble-experiment8")
    parser.add_argument(
        "--wandb-base-url",
        default=None,
        help="W&B logging host; defaults to WANDB_BASE_URL or api.wandb.ai",
    )
    parser.add_argument(
        "--source-wandb-base-url",
        default=WANDB_BASE_URL,
        help="W&B host containing the original base-model runs (default: api.wandb.ai)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-hpo", action="store_true")
    parser.add_argument(
        "--skip-base-retrain",
        action="store_true",
        help="reuse the newest last-epoch base checkpoints instead of retraining them",
    )
    parser.add_argument(
        "--base-checkpoint-prefix",
        default=None,
        help="checkpoint directory prefix (defaults to --study-name)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--experiment-number",
        default="experiment8",
        help="Experiment key in config.yaml (for example experiment8)",
    )
    parser.add_argument(
        "--run-id",
        default="experiment8-optimized-7",
        help="Checkpoint/run ID used by experiment8-optimized-7",
    )
    parser.add_argument(
        "--base-wandb-run",
        action="append",
        default=None,
        metavar="ENTITY/PROJECT/RUN_ID",
        help="Original W&B run path for each base model (repeat exactly 3 times)",
    )
    return parser.parse_args()


def _experiment(args: argparse.Namespace | None = None) -> DictConfig:
    config = OmegaConf.load(CONFIG_PATH)
    experiment_number = args.experiment_number if args is not None else "experiment8"
    run_id = args.run_id if args is not None else "experiment8-optimized-7"
    experiment = select_experiment(config, experiment_number, run_id)
    experiment.wandb.project = experiment.wandb.project
    experiment.wandb.experiment = experiment_number
    return experiment


def _build_loaders(experiment: DictConfig):
    model_cfgs = [build_config(entry) for entry in experiment.models]
    split_loaders = []
    for model_cfg, entry in zip(model_cfgs, experiment.models):
        source_path = entry.get("data_path", model_cfg.paths.data_dir)
        source_path = Path(source_path)
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        validate_data_dir(source_path)
        model_cfg.paths.data_dir = str(source_path)
        split_loaders.append(build_data(model_cfg, "spectral"))
    return model_cfgs, tuple(
        SynchronizedEnsembleLoader([loaders[index] for loaders in split_loaders], shuffle=index == 0)
        for index in range(3)
    )


def _load_pretrained_backbones(experiment: DictConfig, device):
    model_cfgs = [build_config(entry) for entry in experiment.models]
    dirs = [
        ROOT / "checkpoints" / f"{experiment.run_id}-model1",
        ROOT / "checkpoints" / f"{experiment.run_id}-model2",
        ROOT / "checkpoints" / f"{experiment.run_id}-model3",
    ]
    models = []
    for model_cfg, directory in zip(model_cfgs, dirs):
        models.append(load_model(best_ckpt(directory), device, ConfigurableSpectralModel))
    for model in models:
        model.eval()
        model.requires_grad_(False)
    return models


def _suggest_head(trial: optuna.Trial, epochs: int) -> dict:
    architecture = trial.suggest_categorical("architecture", ["weighted_fusion", "gated_attention", "mlp"])
    hidden_widths = []
    if architecture == "mlp":
        n_layers = trial.suggest_int("n_hidden_layers", 1, 3)
        hidden_widths = [
            trial.suggest_int(f"hidden_width_{i}", 64, 512, log=True)
            for i in range(n_layers)
        ]
    return {
        "architecture": architecture,
        "hidden_widths": hidden_widths,
        "head_dropout": trial.suggest_float("head_dropout", 0.1, 0.6),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
        "normalization": trial.suggest_categorical("normalization", ["LayerNorm", "BatchNorm1d", "None"]),
        "activation": trial.suggest_categorical("activation", ["ReLU", "GELU", "SiLU"]),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "scheduler": trial.suggest_categorical("scheduler", ["CosineAnnealingLR", "ReduceLROnPlateau"]),
        "fusion_temperature": trial.suggest_float("fusion_temperature", 0.1, 3.0, log=True),
        "base_logit_scale": trial.suggest_float("base_logit_scale", 0.5, 2.0),
        "feature_noise": trial.suggest_float("feature_noise", 0.0, 0.3),
        "class_weighting": trial.suggest_categorical(
            "class_weighting", ["none", "inverse_sqrt", "inverse"]
        ),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        "epochs": epochs,
    }


def tune(experiment: DictConfig, args: argparse.Namespace) -> optuna.Study:
    set_seed(args.seed)
    pl.seed_everything(args.seed, workers=True)
    _configure_wandb(args.wandb_base_url)
    _, (train_loader, val_loader, test_loader) = _build_loaders(experiment)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = _load_pretrained_backbones(experiment, device)
    num_classes = int(torch.cat((train_loader.y, val_loader.y, test_loader.y)).max().item() + 1)

    storage = f"sqlite:///{args.study_name}.db"
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    def objective(trial: optuna.Trial) -> float:
        run = wandb.init(
            project=args.wandb_project,
            name=f"{args.study_name}-trial-{trial.number}",
            group=args.study_name,
            tags=["optuna_hpo", args.experiment_number],
            reinit=True,
            config={"trial": trial.number},
        )
        trial_seed = args.seed + trial.number
        set_seed(trial_seed)
        try:
            params = _suggest_head(trial, args.epochs)
            run.config.update(params, allow_val_change=True)
            trial_backbones = copy.deepcopy(backbones)
            for model in trial_backbones:
                model.requires_grad_(False)
                model.eval()
            counts = torch.bincount(train_loader.y, minlength=num_classes)
            model = EnsembleHeadModule(trial_backbones, num_classes, params, counts)
            train_loader.generator.manual_seed(trial_seed)
            trainer = pl.Trainer(
                max_epochs=args.epochs,
                accelerator="auto",
                devices=1,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=True,
                callbacks=[
                    EarlyStopping(monitor="val_loss", mode="min", patience=5),
                    ReportValidationAcc(trial),
                ],
            )
            trainer.fit(model, train_loader, val_loader)
            score = float(trainer.callback_metrics["val_acc"].detach().cpu())
            run.log({"val_acc": score, "trial": trial.number})
            trial.set_user_attr("val_acc", score)
            completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not completed or score >= max(t.value for t in completed):
                checkpoint_dir = ROOT / "checkpoints" / args.study_name
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.head.state_dict(), "params": params}, checkpoint_dir / "best_head.pt")
                (checkpoint_dir / "best_head_params.json").write_text(json.dumps(params, indent=2))
            return score
        except optuna.exceptions.TrialPruned:
            raise
        except Exception:
            raise
        finally:
            wandb.finish()

    study.optimize(objective, n_trials=args.n_trials)
    print(json.dumps({
        "study_name": args.study_name,
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
    }, indent=2))
    return study


def replay_lr_schedule(run_path: str, base_url: str):
    previous_url = os.environ.get("WANDB_BASE_URL")
    _configure_wandb(base_url)
    try:
        api = wandb.Api()
        run = api.run(run_path)
        history = list(run.scan_history())
        lr_key = next((key for key in (run.summary.keys() if hasattr(run.summary, "keys") else []) if "lr" in key.lower()), None)
        if lr_key is None:
            lr_key = next((key for row in history for key in row if "lr" in key.lower()), None)
        total_epochs = int(run.summary.get("epoch", 0)) + 1
        max_global_step = max(
            (
                int(row["trainer/global_step"])
                for row in history
                if row.get("trainer/global_step") is not None
            ),
            default=0,
        )
        lrs = []
        for i, row in enumerate(history):
            if lr_key not in row or row[lr_key] is None:
                continue
            raw_epoch = row.get("epoch")
            if raw_epoch is None:
                global_step = int(row.get("trainer/global_step", i))
                epoch = min(
                    total_epochs - 1,
                    int(global_step * total_epochs / max(1, max_global_step + 1)),
                )
            else:
                epoch = int(raw_epoch)
            lrs.append((int(row.get("_step", i)), float(row[lr_key]), epoch))
        if not lrs:
            return {"milestones": [], "factor": 1.0, "epochs": total_epochs, "lr_key": lr_key, "drops": []}
        epoch_lrs = {}
        for step, lr, epoch in lrs:
            epoch_lrs.setdefault(max(epoch, 0), lr)
        ordered = sorted(epoch_lrs.items())
        drops = []
        factors = []
        previous_epoch, previous_lr = ordered[0]
        for epoch, lr in ordered[1:]:
            if lr < previous_lr * 0.999:
                factor = lr / previous_lr
                drops.append({"epoch": epoch, "factor": factor})
                factors.append(factor)
            previous_epoch, previous_lr = epoch, lr
        factor = float(torch.tensor(factors).median()) if factors else 1.0
        milestones = [drop["epoch"] for drop in drops]
        if len(drops) > max(3, total_epochs // 3):
            return {
                "scheduler": "cosine",
                "milestones": [],
                "factor": factor,
                "epochs": total_epochs,
                "lr_key": lr_key,
                "drops": drops,
            }
        total_epochs = max(total_epochs, ordered[-1][0] + 1)
        return {
            "scheduler": "multistep",
            "milestones": milestones,
            "factor": factor,
            "epochs": total_epochs,
            "lr_key": lr_key,
            "drops": drops,
        }
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch LR history for {run_path} from {base_url}. "
            "Check WANDB_BASE_URL, WANDB_API_KEY, and host-specific W&B login."
        ) from exc
    finally:
        if previous_url is not None:
            _configure_wandb(previous_url)


def _merged_loaders(experiment: DictConfig, model_cfgs):
    split_loaders = []
    for model_cfg, entry in zip(model_cfgs, experiment.models):
        source_path = entry.get("data_path", model_cfg.paths.data_dir)
        model_cfg.paths.data_dir = str(source_path)
        split_loaders.append(build_data(model_cfg, "spectral"))
    train_loaders = [merge_loaders(loaders[0], loaders[1]) for loaders in split_loaders]
    test_loaders = [loaders[2] for loaders in split_loaders]
    train_val = SynchronizedEnsembleLoader(train_loaders, shuffle=True)
    test = SynchronizedEnsembleLoader(test_loaders, shuffle=False)
    return train_val, test


def _base_run_paths(experiment: DictConfig, args: argparse.Namespace) -> tuple[str, ...]:
    if args.base_wandb_run:
        base_run_paths = tuple(args.base_wandb_run)
    elif experiment.run_id == "experiment8-optimized-7":
        base_run_paths = BASE_RUN_PATHS
    else:
        raise ValueError(
            "For a custom --run-id, provide exactly three --base-wandb-run paths "
            "for the original base-model runs."
        )
    if len(base_run_paths) != 3:
        raise ValueError(
            "Provide exactly three --base-wandb-run values, one for each base model."
        )
    return base_run_paths


def _existing_base_checkpoints(args: argparse.Namespace) -> list[Path]:
    checkpoints = []
    prefix = args.base_checkpoint_prefix or args.study_name
    for i in range(1, 4):
        checkpoint_dir = ROOT / "checkpoints" / f"{prefix}-model{i}"
        candidates = list(checkpoint_dir.glob("last*.ckpt"))
        if not candidates:
            raise FileNotFoundError(
                f"No last-epoch checkpoint found in {checkpoint_dir}; "
                "remove --skip-base-retrain to train the base models."
            )
        checkpoints.append(max(candidates, key=lambda path: path.stat().st_mtime))
    return checkpoints


def retrain_bases(experiment: DictConfig, args: argparse.Namespace):
    base_run_paths = _base_run_paths(experiment, args)
    replay = [
        replay_lr_schedule(path, args.source_wandb_base_url)
        for path in base_run_paths
    ]
    _configure_wandb(args.wandb_base_url)
    model_cfgs = [build_config(entry) for entry in experiment.models]
    retrained_checkpoints = []
    checkpoint_prefix = args.base_checkpoint_prefix or args.study_name
    for i, (model_cfg, schedule) in enumerate(zip(model_cfgs, replay), start=1):
        set_seed(args.seed + i - 1)
        pl.seed_everything(args.seed + i - 1, workers=True)
        source_path = experiment.models[i - 1].get("data_path", model_cfg.paths.data_dir)
        model_cfg.paths.data_dir = str(source_path)
        model, (train_loader, val_loader, test_loader) = build_spectral_training(model_cfg)
        merged = merge_loaders(train_loader, val_loader)
        if hasattr(merged, "y") and hasattr(merged, "g"):
            model.set_class_counts(torch.bincount(merged.y.view(-1), minlength=model.num_classes))
            model.global_mean.copy_(merged.g.mean(0))
            model.global_std.copy_(merged.g.std(0).clamp_min(1e-6))

        if schedule["milestones"]:
            def configure_optimizers_with_replay(model=self):
                optimizer = torch.optim.AdamW(model.parameters(), lr=model.learning_rate, weight_decay=model.weight_decay)
                scheduler = torch.optim.lr_scheduler.MultiStepLR(
                    optimizer,
                    milestones=schedule["milestones"],
                    gamma=schedule["factor"],
                )
                return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
            model.configure_optimizers = configure_optimizers_with_replay

        checkpoint_dir = ROOT / "checkpoints" / f"{checkpoint_prefix}-model{i}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="model-{epoch:02d}",
            save_top_k=0,
            save_last=True,
        )
        logger = WandbLogger(
            project=args.wandb_project,
            name=f"{args.study_name}-base-model{i}",
            group=args.study_name,
            job_type="base_retrain",
            tags=["final_retrain", "base_model", f"model{i}", args.experiment_number],
            reinit=True,
            config={
                "study_name": args.study_name,
                "experiment_number": args.experiment_number,
                "base_model_index": i,
                "source_run": base_run_paths[i - 1],
                "lr_replay": schedule,
                "model_config": OmegaConf.to_container(model_cfg, resolve=True),
            },
        )
        try:
            trainer = pl.Trainer(
                max_epochs=schedule["epochs"],
                accelerator="auto",
                devices=model_cfg.machine.devices,
                precision=model_cfg.train.get("precision", "32-true"),
                callbacks=[
                    checkpoint_callback,
                    LearningRateMonitor(logging_interval="step"),
                ],
                logger=logger,
                gradient_clip_val=model_cfg.train.gradient_clip_val,
            )
            trainer.fit(model, merged)
        finally:
            logger.experiment.finish()
        checkpoint_path = Path(checkpoint_callback.last_model_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Base model {i} did not save its final checkpoint: {checkpoint_path}"
            )
        retrained_checkpoints.append(checkpoint_path)
    return retrained_checkpoints, replay


def _final_head_params(study: optuna.Study, epochs: int) -> dict:
    best_trial = study.best_trial
    params = dict(best_trial.params)
    required_params = {
        "architecture",
        "head_dropout",
        "weight_decay",
        "normalization",
        "activation",
        "learning_rate",
        "scheduler",
        "fusion_temperature",
        "base_logit_scale",
        "feature_noise",
        "class_weighting",
        "label_smoothing",
    }
    missing_params = sorted(required_params.difference(params))
    if missing_params:
        raise ValueError(
            f"Optuna study {study.study_name!r} best trial {best_trial.number} "
            f"is missing final-head parameters: {', '.join(missing_params)}. "
            "Use the study that produced the tuned ensemble-head trial."
        )
    if params["architecture"] == "mlp":
        if "n_hidden_layers" not in params:
            raise ValueError(
                f"Optuna study {study.study_name!r} best trial {best_trial.number} "
                "is missing n_hidden_layers for its MLP head."
            )
        width_keys = sorted(
            (key for key in params if key.startswith("hidden_width_")),
            key=lambda key: int(key.rsplit("_", 1)[1]),
        )
        if len(width_keys) != int(params["n_hidden_layers"]):
            raise ValueError(
                f"Optuna study {study.study_name!r} best trial {best_trial.number} "
                "has an incomplete set of MLP hidden widths."
            )
        params["hidden_widths"] = tuple(params.pop(key) for key in width_keys)
    else:
        params["hidden_widths"] = ()
    params["epochs"] = epochs
    for key in ("head_dropout", "weight_decay", "learning_rate"):
        params[key] = float(params[key])
    return params


def retrain_head_and_test(experiment: DictConfig, args: argparse.Namespace, study: optuna.Study, retrained_checkpoints, replay):
    best_trial = study.best_trial
    params = _final_head_params(study, args.epochs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = []
    for checkpoint_path in retrained_checkpoints:
        model_cfg = build_config(experiment.models[len(backbones)])
        backbones.append(load_model(checkpoint_path, device, ConfigurableSpectralModel))
    for model in backbones:
        model.requires_grad_(False)
        model.eval()

    train_val, test_loader = _merged_loaders(experiment, [build_config(entry) for entry in experiment.models])
    num_classes = int(torch.cat((train_val.y, test_loader.y)).max().item() + 1)
    counts = torch.bincount(train_val.y, minlength=num_classes)
    model = EnsembleHeadModule(
        copy.deepcopy(backbones),
        num_classes,
        params,
        counts,
        use_validation_scheduler=False,
    )

    _configure_wandb(args.wandb_base_url)
    checkpoint_dir = ROOT / "checkpoints" / f"{args.study_name}-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = WandbLogger(
        project=args.wandb_project,
        name=f"{args.study_name}-final-retrain",
        group=args.study_name,
        tags=["final_retrain", "test_eval", args.experiment_number],
        reinit=True,
        config={
            "study_name": args.study_name,
            "best_trial_number": best_trial.number,
            "best_params": params,
            "base_lr_replay": replay,
        },
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices=1,
        callbacks=[
            ModelCheckpoint(dirpath=str(checkpoint_dir), filename="final-head-{epoch:02d}", save_last=True),
            LearningRateMonitor(logging_interval="step"),
        ],
        logger=logger,
    )
    try:
        trainer.fit(model, train_val)
        test_results = trainer.test(model, dataloaders=test_loader)
        if test_results:
            logger.log_metrics(test_results[0])
        torch.save({"state_dict": model.head.state_dict(), "params": params}, checkpoint_dir / "final_ensemble_head.pt")
        return test_results
    finally:
        wandb.finish()


def main() -> None:
    args = _arguments()
    set_seed(args.seed)
    experiment = _experiment(args)

    if args.skip_hpo:
        study = optuna.load_study(
            study_name=args.study_name,
            storage=f"sqlite:///{args.study_name}.db",
        )
        if not study.best_trial:
            raise RuntimeError("Existing study has no completed trial.")
    else:
        study = tune(experiment, args)

    if args.skip_base_retrain:
        retrained_checkpoints = _existing_base_checkpoints(args)
        replay = []
    else:
        retrained_checkpoints, replay = retrain_bases(experiment, args)
    retrain_head_and_test(experiment, args, study, retrained_checkpoints, replay)


if __name__ == "__main__":
    main()
