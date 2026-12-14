"""Steps 3 & 4: Optuna head tuning (with unfreeze_epoch) and exact-epoch train+val retrain."""

from __future__ import annotations

from src.utils.set_seed import set_seed  # noqa: F401 - must precede CUDA init

import argparse
import copy
import json
import math
import os
from pathlib import Path

import optuna
import pytorch_lightning as pl
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.experiments.ensemble3models.head import (
    DelayedEarlyStopping,
    EnsembleHeadModule,
    SynchronizedEnsembleLoader,
)
from src.experiments.ensemble3models.train_3_models import (
    build_config,
    resolve_data_path,
    select_experiment,
)
from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
from src.models.e3nn.ensemble import best_ckpt, load_model
from src.pipeline.data_loader import build_data, validate_data_dir
from src.utils.model_stats import log_model_params
from src.scripts.hpo import merge_loaders
from src.scripts.train import build_spectral_training


ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = Path(__file__).with_name("config.yaml")
DEFAULT_SEARCH_SPACE_PATH = Path(__file__).with_name("hpo_search_space.yaml")
WANDB_BASE_URL = "https://api.wandb.ai"


def _configure_wandb(base_url: str | None = None) -> str:
    """Select a W&B host and authenticate unless running offline/disabled."""
    mode = os.environ.get("WANDB_MODE", "online").lower()
    selected_url = base_url or os.environ.get("WANDB_BASE_URL") or WANDB_BASE_URL
    if mode in ("offline", "disabled"):
        return selected_url
    os.environ["WANDB_BASE_URL"] = selected_url
    wandb.login(
        key=os.environ.get("WANDB_API_KEY"),
        host=selected_url,
        relogin=False,
        anonymous="never",
    )
    return selected_url


class ReportValidationMetric(pl.Callback):
    """Report per-epoch validation metric to Optuna and record exact best epoch & metrics."""

    def __init__(
        self,
        trial: optuna.Trial,
        metric: str,
        direction: str,
        prune_after_epoch: int = 3,
    ) -> None:
        super().__init__()
        self.trial = trial
        self.metric = metric
        self.direction = direction
        self.prune_after_epoch = max(0, int(prune_after_epoch))
        self.best_value = -math.inf if direction == "maximize" else math.inf
        self.best_epoch: int | None = None
        self.best_metrics: dict[str, float] = {}

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.metric)
        if value is None:
            return
        trial_value = float(value.detach().cpu())
        if not math.isfinite(trial_value):
            raise optuna.exceptions.TrialPruned(f"Non-finite {self.metric}")

        is_better = (
            trial_value > self.best_value
            if self.direction == "maximize"
            else trial_value < self.best_value
        )
        if is_better:
            self.best_value = trial_value
            self.best_epoch = trainer.current_epoch
            self.best_metrics = {
                name: float(val.detach().cpu())
                for name, val in trainer.callback_metrics.items()
                if name.startswith("val_") and torch.is_tensor(val)
            }

        self.trial.report(trial_value, step=trainer.current_epoch)
        if trainer.current_epoch >= self.prune_after_epoch and self.trial.should_prune():
            raise optuna.exceptions.TrialPruned()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-number",
        required=True,
        help="Experiment key in config.yaml (for example experiment26).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Step 1 run_id whose backbone checkpoints live under checkpoints/<run-id>-model{1,2,3}.",
    )
    parser.add_argument(
        "--dataset-family",
        default=None,
        help="Optional override for config.yaml dataset_family.",
    )
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--study-name", default=None)
    parser.add_argument(
        "--objective",
        choices=("loss", "accuracy"),
        default="loss",
        help="minimize validation loss (default) or maximize validation accuracy",
    )
    parser.add_argument(
        "--wandb-project",
        default=None,
        help="Fallback W&B project if step-specific projects are not set.",
    )
    parser.add_argument(
        "--wandb-hpo-project",
        default=None,
        help="W&B project for Step 3 Optuna trials (defaults to config wandb.step3_hpo_project).",
    )
    parser.add_argument(
        "--wandb-final-project",
        default=None,
        help="W&B project for Step 4 final train+val retrains & test eval (defaults to config wandb.step4_final_project).",
    )
    parser.add_argument(
        "--wandb-base-url",
        default=None,
        help="W&B logging host; defaults to WANDB_BASE_URL or api.wandb.ai",
    )
    parser.add_argument(
        "--source-wandb-base-url",
        default=WANDB_BASE_URL,
        help="W&B host for optional fallback when local train_summary.json is absent",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="Run Step 3 Optuna head tuning only (skip Step 4 train+val retrain).",
    )
    parser.add_argument("--skip-hpo", action="store_true")
    parser.add_argument(
        "--skip-base-retrain",
        action="store_true",
        help="Reuse existing last-epoch retrained base checkpoints instead of retraining them.",
    )
    parser.add_argument(
        "--base-checkpoint-prefix",
        default=None,
        help="Checkpoint directory prefix for Step 4 base retrain (defaults to <study-name>-final-bases).",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--base-wandb-run",
        action="append",
        default=None,
        metavar="ENTITY/PROJECT/RUN_ID",
        help="Optional fallback W&B run path for each base model (repeat 3 times) if train_summary.json is missing.",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=ROOT,
        help="Directory where the Optuna SQLite database is stored.",
    )
    parser.add_argument(
        "--search-space",
        type=Path,
        default=None,
        help="YAML file defining the Optuna search space with enabled/disabled toggles (defaults to hpo_search_space.yaml).",
    )
    return parser.parse_args()


def _wandb_tags(args: argparse.Namespace, trial_number: int, *run_tags: str) -> list[str]:
    return [
        *run_tags,
        args.experiment_number,
        f"run:{args.run_id}",
        f"hpo-trial-{trial_number}",
        f"objective-{args.objective}",
        f"study-{args.study_name}",
        f"seed:{args.seed}",
    ]


def _load_experiment(args: argparse.Namespace) -> DictConfig:
    config = OmegaConf.load(CONFIG_PATH)
    if args.dataset_family:
        config.dataset_family = args.dataset_family
    run_id = args.run_id or args.experiment_number
    args.run_id = run_id
    experiment = select_experiment(config, args.experiment_number, run_id)

    hpo_cfg = experiment.get("hpo", {})
    if args.n_trials is None:
        args.n_trials = int(hpo_cfg.get("n_trials", 50))
    if args.epochs is None:
        args.epochs = int(hpo_cfg.get("epochs", 50))
    if args.patience is None:
        args.patience = int(hpo_cfg.get("patience", 5))
    if args.study_name is None:
        args.study_name = f"optimize_head_{run_id}"
    if args.wandb_project is None:
        args.wandb_project = str(
            experiment.get("wandb", {}).get("project", "ligand-identification-ensembles")
        )
    if args.wandb_hpo_project is None:
        args.wandb_hpo_project = str(
            experiment.get("wandb", {}).get("step3_hpo_project") or args.wandb_project
        )
    if args.wandb_final_project is None:
        args.wandb_final_project = str(
            experiment.get("wandb", {}).get("step4_final_project") or args.wandb_project
        )
    if args.search_space is None:
        cfg_space = hpo_cfg.get("search_space")
        if cfg_space:
            p = Path(cfg_space)
            args.search_space = p if p.is_absolute() else CONFIG_PATH.parent / p
        else:
            args.search_space = DEFAULT_SEARCH_SPACE_PATH
    return experiment


def _build_loaders(experiment: DictConfig, seed: int):
    model_cfgs = [build_config(entry) for entry in experiment.models]
    split_loaders = []
    for model_cfg, entry in zip(model_cfgs, experiment.models):
        source_path = resolve_data_path(entry.get("data_path", model_cfg.paths.data_dir))
        validate_data_dir(Path(source_path))
        model_cfg.paths.data_dir = source_path
        model_cfg.seed = seed
        split_loaders.append(build_data(model_cfg, "spectral"))
    return model_cfgs, tuple(
        SynchronizedEnsembleLoader(
            [loaders[index] for loaders in split_loaders],
            shuffle=(index == 0),
            seed=seed,
        )
        for index in range(3)
    )


def _load_pretrained_backbones(experiment: DictConfig, device):
    dirs = [
        ROOT / "checkpoints" / f"{experiment.run_id}-{entry.name}"
        for entry in experiment.models
    ]
    models = []
    for directory in dirs:
        models.append(load_model(best_ckpt(directory), device, ConfigurableSpectralModel))
    for model in models:
        model.eval()
        model.requires_grad_(False)
    return models


def load_search_space(path: Path) -> dict[str, dict]:
    """Load and validate the YAML-defined Optuna head search space."""
    if not path.is_file():
        raise FileNotFoundError(f"HPO search-space YAML not found: {path}")
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Search space {path} must be a YAML mapping.")
    return raw


def _condition_met(when: dict | None, resolved: dict) -> bool:
    if not when:
        return True
    for key, expected in when.items():
        actual = resolved.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


def _finalize_head_dict(raw_params: dict, epochs: int) -> dict:
    """Normalize flat sampled/reconstructed YAML params into EnsembleHeadModule kwargs."""
    params = dict(raw_params)
    arch = str(params.get("architecture", "mlp"))
    if arch in ("mlp", "stacked_residual", "calibrated_moe"):
        n_layers = int(params.get("n_hidden_layers", 0))
        widths = [int(params[f"hidden_width_{i}"]) for i in range(n_layers)]
        params["hidden_widths"] = widths
    else:
        params["hidden_widths"] = []

    if not bool(params.get("unfreeze_backbones", False)):
        params["unfreeze_epoch"] = None
        params["backbone_lr_scale"] = 0.0
    elif params.get("unfreeze_epoch") is not None:
        params["unfreeze_epoch"] = int(params["unfreeze_epoch"])
        params["backbone_lr_scale"] = float(params.get("backbone_lr_scale", 0.1))

    if not bool(params.get("use_soft_rank", False)):
        params["soft_rank_weight"] = 0.0
        params["soft_rank_temp"] = 1.0
    if not bool(params.get("use_mixup", False)):
        params["mixup_alpha"] = 0.0
    if arch == "calibrated_moe":
        params["use_uncertainty_features"] = True

    params.setdefault("scheduler_patience", 3)
    params["epochs"] = int(epochs)
    return params


def _suggest_head(
    trial: optuna.Trial,
    epochs: int,
    search_space: dict[str, dict],
) -> dict:
    """Sample all enabled & active parameters defined in ``hpo_search_space.yaml``."""
    resolved: dict = {}
    for name, spec in search_space.items():
        if not isinstance(spec, dict):
            continue
        enabled = bool(spec.get("enabled", True))
        active = _condition_met(spec.get("when"), resolved)
        if not enabled or not active:
            resolved[name] = spec.get("default")
            continue

        kind = str(spec["type"]).lower()
        if kind == "categorical":
            resolved[name] = trial.suggest_categorical(name, list(spec["values"]))
        elif kind == "int":
            low = int(spec["low"])
            high = int(spec["high"])
            if spec.get("cap_by_epochs_minus_1"):
                high = min(high, max(0, int(epochs) - 1))
            high = max(low, high)
            step = int(spec.get("step", 1))
            log = bool(spec.get("log", False))
            if log:
                resolved[name] = trial.suggest_int(name, low, high, log=True)
            else:
                resolved[name] = trial.suggest_int(name, low, high, step=step)
        elif kind == "float":
            low = float(spec["low"])
            high = float(spec["high"])
            log = bool(spec.get("log", False))
            step = spec.get("step")
            if step is not None:
                resolved[name] = trial.suggest_float(name, low, high, step=float(step))
            else:
                resolved[name] = trial.suggest_float(name, low, high, log=log)
        else:
            raise ValueError(f"Unsupported search-space type {kind!r} for {name!r}.")

    return _finalize_head_dict(resolved, epochs)


def _filter_enqueue_preset(preset: dict, search_space: dict[str, dict], epochs: int) -> dict:
    """Keep only keys that are enabled and active under the current search-space YAML."""
    filtered: dict = {}
    resolved: dict = {}
    for name, spec in search_space.items():
        if not isinstance(spec, dict):
            continue
        enabled = bool(spec.get("enabled", True))
        active = _condition_met(spec.get("when"), resolved)
        val = preset.get(name, spec.get("default"))
        if enabled and active and name in preset:
            if spec.get("cap_by_epochs_minus_1") and val is not None:
                val = min(int(val), max(0, int(epochs) - 1))
            filtered[name] = val
            resolved[name] = val
        else:
            resolved[name] = spec.get("default")
    return filtered


def _build_and_print_ablation_report(
    study: optuna.Study,
    search_space: dict[str, dict],
    checkpoint_dir: Path,
) -> dict:
    """Summarize ON-vs-OFF / categorical ablation performance and parameter importances."""
    ablation_summary: dict[str, dict] = {}
    for name, spec in search_space.items():
        if not isinstance(spec, dict) or not spec.get("enabled", True):
            continue
        if str(spec.get("type", "")).lower() != "categorical":
            continue
        by_val: dict[str, dict] = {}
        for t in study.trials:
            if name not in t.params:
                continue
            val_key = str(t.params[name])
            bucket = by_val.setdefault(
                val_key,
                {"complete": 0, "pruned": 0, "values": [], "mean_ranks": []},
            )
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None:
                bucket["complete"] += 1
                bucket["values"].append(float(t.value))
                mr = (t.user_attrs.get("best_metrics") or {}).get("val_mean_rank")
                if mr is not None:
                    bucket["mean_ranks"].append(float(mr))
            elif t.state == optuna.trial.TrialState.PRUNED:
                bucket["pruned"] += 1

        if by_val:
            formatted = {}
            for val_key, bucket in sorted(by_val.items()):
                vals = bucket["values"]
                mrs = bucket["mean_ranks"]
                formatted[val_key] = {
                    "complete": bucket["complete"],
                    "pruned": bucket["pruned"],
                    "best_objective": min(vals) if vals else None,
                    "mean_objective": (sum(vals) / len(vals)) if vals else None,
                    "best_mean_rank": min(mrs) if mrs else None,
                }
            ablation_summary[name] = formatted

    importances: dict[str, float] = {}
    completed_trials = [
        t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
    ]
    if len(completed_trials) >= 4:
        try:
            importances = {
                k: float(v)
                for k, v in optuna.importance.get_param_importances(study).items()
            }
        except Exception:
            importances = {}

    report = {
        "study_name": study.study_name,
        "n_complete": len(completed_trials),
        "n_pruned": sum(
            1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED
        ),
        "best_trial": study.best_trial.number if completed_trials else None,
        "best_value": float(study.best_value) if completed_trials else None,
        "ablations": ablation_summary,
        "param_importances": importances,
    }
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "ablation_report.json").write_text(json.dumps(report, indent=2))

    print("\n=== Optuna Ablation Summary ===")
    for param_name, buckets in ablation_summary.items():
        parts = []
        for val_key, stats in buckets.items():
            best_s = f"{stats['best_objective']:.4f}" if stats["best_objective"] is not None else "-"
            mr_s = f"{stats['best_mean_rank']:.2f}" if stats["best_mean_rank"] is not None else "-"
            parts.append(
                f"{val_key}: best={best_s}, mean_rank={mr_s} "
                f"(done={stats['complete']}, pruned={stats['pruned']})"
            )
        print(f"  {param_name:26s} | " + " ; ".join(parts))
    if importances:
        top_imp = list(importances.items())[:10]
        print("  Top parameter importances: " + ", ".join(f"{k}={v:.3f}" for k, v in top_imp))
    return report


def _study_storage(args: argparse.Namespace) -> str:
    args.storage_dir.mkdir(parents=True, exist_ok=True)
    db_path = (args.storage_dir / f"{args.study_name}.db").resolve()
    return f"sqlite:///{db_path}"


def tune(experiment: DictConfig, args: argparse.Namespace) -> optuna.Study:
    set_seed(args.seed)
    pl.seed_everything(args.seed, workers=True)
    _configure_wandb(args.wandb_base_url)

    _, (train_loader, val_loader, _) = _build_loaders(experiment, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = _load_pretrained_backbones(experiment, device)
    num_classes = int(train_loader.num_classes)
    hpo_cfg = experiment.get("hpo", OmegaConf.create({}))
    search_space = load_search_space(args.search_space)
    enabled_params = [
        k for k, v in search_space.items() if isinstance(v, dict) and v.get("enabled", True)
    ]
    print(
        f"Loaded search space {args.search_space} "
        f"({len(enabled_params)} enabled parameters)"
    )

    metric, direction = {
        "accuracy": ("val_acc", "maximize"),
        "loss": ("val_loss", "minimize"),
    }[args.objective]

    study = optuna.create_study(
        study_name=args.study_name,
        storage=_study_storage(args),
        load_if_exists=True,
        direction=direction,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )
    if study.direction.name.lower() != direction:
        raise ValueError(
            f"Study {args.study_name!r} already optimizes {study.direction.name.lower()}; "
            f"use a different --study-name for the {args.objective} objective."
        )

    enqueue_list = OmegaConf.to_container(
        hpo_cfg.get("enqueue_trials", []), resolve=True
    ) or []
    if enqueue_list and len(study.trials) == 0:
        for preset in enqueue_list:
            if isinstance(preset, dict):
                filtered = _filter_enqueue_preset(preset, search_space, args.epochs)
                if filtered:
                    study.enqueue_trial(filtered)

    def objective(trial: optuna.Trial) -> float:
        trial_seed = args.seed + trial.number
        set_seed(trial_seed)
        pl.seed_everything(trial_seed, workers=True)

        params = _suggest_head(trial, args.epochs, search_space)
        logger = WandbLogger(
            project=args.wandb_hpo_project,
            name=f"{args.study_name}-trial-{trial.number:03d}",
            group=args.study_name,
            job_type="step3_head_hpo",
            tags=_wandb_tags(args, trial.number, "step3-head-hpo", "optuna_hpo"),
            reinit=True,
            config={
                "trial": trial.number,
                "objective": args.objective,
                "study_name": args.study_name,
                "experiment_number": args.experiment_number,
                "run_id": args.run_id,
                "trial_seed": trial_seed,
                **params,
            },
        )
        wandb_run = logger.experiment
        try:
            trial_backbones = copy.deepcopy(backbones)
            for b in trial_backbones:
                b.requires_grad_(False)
                b.eval()
            counts = torch.bincount(train_loader.y.view(-1), minlength=num_classes)
            model = EnsembleHeadModule(
                backbones=trial_backbones,
                num_classes=num_classes,
                params=params,
                class_counts=counts,
                use_validation_scheduler=True,
            )
            log_model_params(wandb_run, model)
            train_loader.generator.manual_seed(trial_seed)

            unfreeze_ep = params["unfreeze_epoch"]
            early_stop_start = unfreeze_ep if unfreeze_ep is not None else 0
            prune_after = (unfreeze_ep + 3) if unfreeze_ep is not None else 3

            metric_reporter = ReportValidationMetric(
                trial, metric, direction, prune_after_epoch=prune_after
            )
            trainer = pl.Trainer(
                max_epochs=args.epochs,
                accelerator="auto",
                devices=1,
                logger=logger,
                enable_checkpointing=False,
                enable_progress_bar=True,
                deterministic=True,
                callbacks=[
                    DelayedEarlyStopping(
                        start_epoch=early_stop_start,
                        monitor=metric,
                        mode="min" if direction == "minimize" else "max",
                        patience=args.patience,
                    ),
                    LearningRateMonitor(logging_interval="epoch"),
                    metric_reporter,
                ],
            )
            trainer.fit(model, train_loader, val_loader)
            if metric_reporter.best_epoch is None:
                raise RuntimeError(
                    f"Training did not report {metric} for any validation epoch."
                )

            score = metric_reporter.best_value
            best_epochs = metric_reporter.best_epoch + 1
            lr_history = model.epoch_lrs[:best_epochs]

            wandb_run.summary.update(
                {
                    **{f"best_{k}": v for k, v in metric_reporter.best_metrics.items()},
                    f"best_{metric}": score,
                    "best_epochs": best_epochs,
                    "unfreeze_epoch": unfreeze_ep,
                    "objective_value": score,
                    "trial": trial.number,
                }
            )
            trial.set_user_attr(metric, score)
            trial.set_user_attr("best_epochs", best_epochs)
            trial.set_user_attr("best_metrics", metric_reporter.best_metrics)
            trial.set_user_attr("lr_history", lr_history)

            completed = [
                t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE
            ]
            best_completed = (
                min((t.value for t in completed), default=None)
                if direction == "minimize"
                else max((t.value for t in completed), default=None)
            )
            is_best = best_completed is None or (
                score <= best_completed
                if direction == "minimize"
                else score >= best_completed
            )
            if is_best:
                checkpoint_dir = ROOT / "checkpoints" / args.study_name
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                best_params = {**params, "epochs": best_epochs}
                torch.save(
                    {"state_dict": model.head.state_dict(), "params": best_params},
                    checkpoint_dir / "best_head.pt",
                )
                (checkpoint_dir / "best_head_params.json").write_text(
                    json.dumps(
                        {
                            "trial_number": trial.number,
                            "objective": args.objective,
                            "best_value": score,
                            "best_epochs": best_epochs,
                            "best_metrics": metric_reporter.best_metrics,
                            "lr_history": lr_history,
                            "params": best_params,
                        },
                        indent=2,
                    )
                )
            return score
        finally:
            wandb_run.finish()

    study.optimize(objective, n_trials=args.n_trials)
    _build_and_print_ablation_report(
        study, search_space, ROOT / "checkpoints" / args.study_name
    )
    print(
        json.dumps(
            {
                "study_name": args.study_name,
                "best_trial": study.best_trial.number,
                "best_value": study.best_value,
                "best_epochs": study.best_trial.user_attrs.get("best_epochs"),
                "best_params": study.best_trial.params,
            },
            indent=2,
        )
    )
    return study


def _best_validation_epoch(
    history: list[dict], total_epochs: int, max_global_step: int, objective: str
) -> tuple[int, float]:
    metric_key = "val_loss" if objective == "loss" else "val_acc"
    candidates = []
    for row in history:
        value = row.get(metric_key)
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value):
            continue
        raw_epoch = row.get("epoch")
        if raw_epoch is None:
            raw_global_step = row.get("trainer/global_step")
            if raw_global_step is None:
                continue
            epoch = min(
                total_epochs - 1,
                int(int(raw_global_step) * total_epochs / max(1, max_global_step + 1)),
            )
        else:
            epoch = int(raw_epoch)
        if 0 <= epoch < total_epochs:
            candidates.append((epoch, value))
    if not candidates:
        raise ValueError(f"W&B history contains no epoch-indexed {metric_key} values.")
    return (
        min(candidates, key=lambda c: c[1])
        if objective == "loss"
        else max(candidates, key=lambda c: c[1])
    )


def _best_head_epochs(trial: optuna.trial.FrozenTrial, direction: str) -> int:
    stored_epochs = trial.user_attrs.get("best_epochs")
    if stored_epochs is not None:
        if int(stored_epochs) < 1:
            raise ValueError(
                f"Trial {trial.number} has invalid best_epochs={stored_epochs}."
            )
        return int(stored_epochs)

    intermediate_values = trial.intermediate_values
    if not intermediate_values:
        raise ValueError(
            f"Best trial {trial.number} has no per-epoch validation values in the study DB; "
            "rerun head tuning to record its best epoch."
        )
    best_step, _ = (
        min(intermediate_values.items(), key=lambda item: item[1])
        if direction == "minimize"
        else max(intermediate_values.items(), key=lambda item: item[1])
    )
    return int(best_step) + 1


def _schedule_from_local_summary(backbone_dir: Path) -> dict | None:
    summary_path = backbone_dir / "train_summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text())
    best_epoch = summary.get("best_epoch")
    if best_epoch is None or int(best_epoch) < 1:
        return None
    best_epoch = int(best_epoch)
    epoch_lrs = list(summary.get("epoch_lrs") or [])[:best_epoch]
    return {
        "source": str(summary_path),
        "epochs": best_epoch,
        "best_epoch_0idx": best_epoch - 1,
        "best_val_loss": summary.get("best_val_loss"),
        "epoch_lrs": epoch_lrs,
        "scheduler": "replay" if epoch_lrs else "cosine",
    }


def _schedule_from_wandb(run_path: str, base_url: str, objective: str) -> dict:
    previous_url = os.environ.get("WANDB_BASE_URL")
    _configure_wandb(base_url)
    try:
        api = wandb.Api()
        run = api.run(run_path)
        history = list(run.scan_history())
        summary_epoch = run.summary.get("epoch")
        total_epochs = int(summary_epoch) + 1 if summary_epoch is not None else 1
        history_epochs = [
            int(row["epoch"]) for row in history if row.get("epoch") is not None
        ]
        total_epochs = max(total_epochs, max(history_epochs, default=0) + 1)
        max_global_step = max(
            (
                int(row["trainer/global_step"])
                for row in history
                if row.get("trainer/global_step") is not None
            ),
            default=0,
        )
        best_epoch, best_val_metric = _best_validation_epoch(
            history, total_epochs, max_global_step, objective
        )
        training_epochs = best_epoch + 1
        lr_key = next(
            (key for row in history for key in row if "lr" in key.lower()),
            None,
        )
        epoch_lrs_map: dict[int, float] = {}
        for i, row in enumerate(history):
            if lr_key is None or row.get(lr_key) is None:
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
            if 0 <= epoch < training_epochs:
                epoch_lrs_map[epoch] = float(row[lr_key])
        epoch_lrs = [
            epoch_lrs_map[e] for e in sorted(epoch_lrs_map) if e < training_epochs
        ]
        return {
            "source": run_path,
            "epochs": training_epochs,
            "best_epoch_0idx": best_epoch,
            "best_val_metric": best_val_metric,
            "epoch_lrs": epoch_lrs,
            "scheduler": "replay" if len(epoch_lrs) == training_epochs else "cosine",
        }
    finally:
        if previous_url is not None:
            _configure_wandb(previous_url)


def _resolve_base_schedules(
    experiment: DictConfig, args: argparse.Namespace
) -> list[dict]:
    schedules: list[dict] = []
    backbone_dirs = [
        ROOT / "checkpoints" / f"{experiment.run_id}-{entry.name}"
        for entry in experiment.models
    ]
    for i, bdir in enumerate(backbone_dirs):
        local = _schedule_from_local_summary(bdir)
        if local is not None:
            schedules.append(local)
        elif args.base_wandb_run and len(args.base_wandb_run) == 3:
            schedules.append(
                _schedule_from_wandb(
                    args.base_wandb_run[i], args.source_wandb_base_url, args.objective
                )
            )
        else:
            raise FileNotFoundError(
                f"Missing {bdir / 'train_summary.json'} for base model {i + 1}. "
                "Re-run Step 1 (train_3_models) or pass three --base-wandb-run paths."
            )
    return schedules


def _merged_loaders(experiment: DictConfig, model_cfgs, seed: int):
    split_loaders = []
    for model_cfg, entry in zip(model_cfgs, experiment.models):
        source_path = resolve_data_path(entry.get("data_path", model_cfg.paths.data_dir))
        validate_data_dir(Path(source_path))
        model_cfg.paths.data_dir = source_path
        model_cfg.seed = seed
        split_loaders.append(build_data(model_cfg, "spectral"))
    train_loaders = [
        merge_loaders(loaders[0], loaders[1], seed=seed) for loaders in split_loaders
    ]
    test_loaders = [loaders[2] for loaders in split_loaders]
    train_val = SynchronizedEnsembleLoader(train_loaders, shuffle=True, seed=seed)
    test = SynchronizedEnsembleLoader(test_loaders, shuffle=False, seed=seed)
    return train_val, test


def _existing_base_checkpoints(
    experiment: DictConfig, args: argparse.Namespace
) -> list[Path]:
    checkpoints = []
    prefix = args.base_checkpoint_prefix or f"{args.study_name}-final-bases"
    for entry in experiment.models:
        checkpoint_dir = ROOT / "checkpoints" / f"{prefix}-{entry.name}"
        candidates = list(checkpoint_dir.glob("last*.ckpt"))
        if not candidates:
            raise FileNotFoundError(
                f"No last-epoch checkpoint found in {checkpoint_dir}; "
                "remove --skip-base-retrain to train the base models."
            )
        checkpoints.append(max(candidates, key=lambda path: path.stat().st_mtime))
    return checkpoints


def retrain_bases(
    experiment: DictConfig, args: argparse.Namespace, best_trial_number: int
):
    schedules = _resolve_base_schedules(experiment, args)
    _configure_wandb(args.wandb_base_url)
    model_cfgs = [build_config(entry) for entry in experiment.models]
    retrained_checkpoints: list[Path] = []
    checkpoint_prefix = args.base_checkpoint_prefix or f"{args.study_name}-final-bases"

    for i, (entry, model_cfg, schedule) in enumerate(
        zip(experiment.models, model_cfgs, schedules), start=1
    ):
        model_seed = args.seed + i - 1
        set_seed(model_seed)
        pl.seed_everything(model_seed, workers=True)

        source_path = resolve_data_path(entry.get("data_path", model_cfg.paths.data_dir))
        model_cfg.paths.data_dir = source_path
        model_cfg.seed = model_seed

        loss_cfg = OmegaConf.to_container(experiment.loss, resolve=True)
        per_model_ls = entry.get("label_smoothing")
        if per_model_ls is not None and loss_cfg.get("name", "baseline") == "baseline":
            loss_cfg["label_smoothing"] = float(per_model_ls)
        model_cfg.train.loss = OmegaConf.create(loss_cfg)

        model, (train_loader, val_loader, _) = build_spectral_training(model_cfg)
        merged = merge_loaders(train_loader, val_loader, seed=model_seed)
        if hasattr(merged, "y") and hasattr(merged, "g"):
            model.set_class_counts(
                torch.bincount(merged.y.view(-1), minlength=model.num_classes)
            )
            model.global_mean.copy_(merged.g.mean(0))
            model.global_std.copy_(merged.g.std(0).clamp_min(1e-6))

        print(
            f"Step 4 Base model {i} ({entry.name}): training {schedule['epochs']} epochs "
            f"on train+val (source={schedule['source']})"
        )

        epoch_lrs = schedule.get("epoch_lrs") or []
        if schedule.get("scheduler") == "replay" and epoch_lrs:
            base_lr = max(float(model.learning_rate), 1e-12)

            def configure_optimizers_with_replay(
                model=model, lrs=epoch_lrs, base_lr=base_lr
            ):
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=model.learning_rate,
                    weight_decay=model.weight_decay,
                )

                def lr_factor(epoch: int) -> float:
                    return float(lrs[min(max(epoch, 0), len(lrs) - 1)]) / base_lr

                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, lr_lambda=lr_factor
                )
                return {
                    "optimizer": optimizer,
                    "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
                }

            model.configure_optimizers = configure_optimizers_with_replay

        checkpoint_dir = ROOT / "checkpoints" / f"{checkpoint_prefix}-{entry.name}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_callback = ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="model-{epoch:02d}",
            save_top_k=0,
            save_last=True,
        )
        logger = WandbLogger(
            project=args.wandb_final_project,
            name=f"{args.study_name}-final-base-{entry.name}",
            group=args.study_name,
            job_type="step4_base_retrain",
            tags=_wandb_tags(
                args,
                best_trial_number,
                "step4-final-retrain",
                "base_model",
                entry.name,
            ),
            reinit=True,
            config={
                "study_name": args.study_name,
                "experiment_number": args.experiment_number,
                "best_trial_number": best_trial_number,
                "objective": args.objective,
                "base_model_index": i,
                "lr_replay": schedule,
                "model_config": OmegaConf.to_container(model_cfg, resolve=True),
            },
        )
        try:
            log_model_params(logger.experiment, model)
            trainer = pl.Trainer(
                max_epochs=int(schedule["epochs"]),
                accelerator="auto",
                devices=model_cfg.machine.devices,
                precision=model_cfg.train.get("precision", "32-true"),
                callbacks=[
                    checkpoint_callback,
                    LearningRateMonitor(logging_interval="step"),
                ],
                logger=logger,
                gradient_clip_val=model_cfg.train.gradient_clip_val,
                deterministic=True,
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
    return retrained_checkpoints, schedules


def _final_head_params(
    study: optuna.Study,
    search_space: dict[str, dict] | None = None,
) -> tuple[dict, list[float] | None]:
    best_trial = study.best_trial
    raw_trial = dict(best_trial.params)
    best_epochs = _best_head_epochs(best_trial, study.direction.name.lower())

    # Merge with search-space defaults so disabled (frozen) parameters are preserved.
    resolved: dict = {}
    if search_space is not None:
        for name, spec in search_space.items():
            if not isinstance(spec, dict):
                continue
            if name in raw_trial:
                resolved[name] = raw_trial[name]
            else:
                resolved[name] = spec.get("default")
        # Keep any extra keys stored on the trial (for backward compatibility).
        for name, val in raw_trial.items():
            resolved.setdefault(name, val)
    else:
        resolved = raw_trial

    params = _finalize_head_dict(resolved, best_epochs)
    for key in ("head_dropout", "weight_decay", "learning_rate", "label_smoothing"):
        params[key] = float(params[key])

    lr_history = best_trial.user_attrs.get("lr_history")
    if lr_history is not None:
        lr_history = [float(x) for x in lr_history[:best_epochs]]
    return params, lr_history


def retrain_head_and_test(
    experiment: DictConfig,
    args: argparse.Namespace,
    study: optuna.Study,
    retrained_checkpoints: list[Path],
    base_schedules: list[dict],
):
    best_trial = study.best_trial
    search_space = load_search_space(args.search_space)
    params, lr_history = _final_head_params(study, search_space=search_space)

    set_seed(args.seed)
    pl.seed_everything(args.seed, workers=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbones = [
        load_model(checkpoint_path, device, ConfigurableSpectralModel)
        for checkpoint_path in retrained_checkpoints
    ]
    for b in backbones:
        b.requires_grad_(False)
        b.eval()

    model_cfgs = [build_config(entry) for entry in experiment.models]
    train_val, test_loader = _merged_loaders(experiment, model_cfgs, seed=args.seed)
    num_classes = int(train_val.num_classes)
    counts = torch.bincount(train_val.y.view(-1), minlength=num_classes)

    model = EnsembleHeadModule(
        backbones=copy.deepcopy(backbones),
        num_classes=num_classes,
        params=params,
        class_counts=counts,
        use_validation_scheduler=False,
        lr_schedule_replay=lr_history,
    )

    print(
        f"Step 4 Final head retrain on train+val for EXACTLY {params['epochs']} epoch(s) "
        f"(unfreeze_epoch={params['unfreeze_epoch']}, architecture={params['architecture']})"
    )

    _configure_wandb(args.wandb_base_url)
    checkpoint_dir = ROOT / "checkpoints" / f"{args.study_name}-final"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = WandbLogger(
        project=args.wandb_final_project,
        name=f"{args.study_name}-final-retrain",
        group=args.study_name,
        job_type="step4_final_test",
        tags=_wandb_tags(
            args, best_trial.number, "step4-final-retrain", "test_eval"
        ),
        reinit=True,
        config={
            "study_name": args.study_name,
            "experiment_number": args.experiment_number,
            "run_id": args.run_id,
            "best_trial_number": best_trial.number,
            "objective": args.objective,
            "best_params": params,
            "lr_history_replayed": lr_history,
            "base_lr_replay": base_schedules,
        },
    )
    wandb_run = logger.experiment
    param_stats = log_model_params(wandb_run, model)
    trainer = pl.Trainer(
        max_epochs=int(params["epochs"]),
        accelerator="auto",
        devices=1,
        deterministic=True,
        callbacks=[
            ModelCheckpoint(
                dirpath=str(checkpoint_dir),
                filename="final-head-{epoch:02d}",
                save_top_k=0,
                save_last=True,
            ),
            LearningRateMonitor(logging_interval="epoch"),
        ],
        logger=logger,
    )
    try:
        trainer.fit(model, train_val)
        test_results = trainer.test(model, dataloaders=test_loader)
        test_metrics = (
            {k: float(v) for k, v in test_results[0].items()} if test_results else {}
        )
        if test_metrics:
            wandb_run.summary.update(test_metrics)
        torch.save(
            {"state_dict": model.head.state_dict(), "params": params},
            checkpoint_dir / "final_ensemble_head.pt",
        )
        (checkpoint_dir / "final_test_summary.json").write_text(
            json.dumps(
                {
                    "study_name": args.study_name,
                    "experiment_number": args.experiment_number,
                    "run_id": args.run_id,
                    "best_trial_number": best_trial.number,
                    "objective": args.objective,
                    "final_epochs": int(params["epochs"]),
                    "unfreeze_epoch": params["unfreeze_epoch"],
                    "best_params": params,
                    "base_schedules": base_schedules,
                    "model_params": param_stats,
                    "test_metrics": test_metrics,
                },
                indent=2,
            )
        )
        return test_results
    finally:
        wandb_run.finish()


def main() -> None:
    args = _arguments()
    set_seed(args.seed)
    pl.seed_everything(args.seed, workers=True)
    experiment = _load_experiment(args)

    if args.skip_hpo:
        study = optuna.load_study(
            study_name=args.study_name,
            storage=_study_storage(args),
        )
        expected_direction = "minimize" if args.objective == "loss" else "maximize"
        if study.direction.name.lower() != expected_direction:
            raise ValueError(
                f"Study {args.study_name!r} optimizes {study.direction.name.lower()}, "
                f"not {args.objective}; pass the matching --objective."
            )
        if not study.best_trial:
            raise RuntimeError("Existing study has no completed trial.")
    else:
        study = tune(experiment, args)

    if args.tune_only:
        return

    if args.skip_base_retrain:
        retrained_checkpoints = _existing_base_checkpoints(experiment, args)
        base_schedules = []
    else:
        retrained_checkpoints, base_schedules = retrain_bases(
            experiment, args, study.best_trial.number
        )
    retrain_head_and_test(
        experiment, args, study, retrained_checkpoints, base_schedules
    )


if __name__ == "__main__":
    main()
