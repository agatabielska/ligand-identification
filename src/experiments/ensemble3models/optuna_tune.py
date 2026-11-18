"""Optuna tuning for the reusable stacked ensemble head.

The default stage tunes only the head while all three pretrained backbones are
frozen.  Run the same study with ``--stage whole`` after selecting the head to
measure whether fine-tuning the backbones is worthwhile.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import optuna
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping

from src.utils.set_seed import set_seed


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-number", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--stage", choices=("head", "whole"), default="head")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--study-name")
    parser.add_argument("--storage", type=Path, default=Path("results/optuna.sqlite3"))
    parser.add_argument("--train-best", action="store_true")
    return parser.parse_args()


def _load_experiment(args: argparse.Namespace) -> DictConfig:
    from src.experiments.ensemble3models.train_3_models import select_experiment

    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    return select_experiment(config, args.experiment_number, args.run_id)


def _build_loaders(experiment_cfg: DictConfig):
    from src.experiments.ensemble3models.train_3_models import ROOT, build_config
    from src.experiments.ensemble3models.train_head import SynchronizedEnsembleLoader
    from src.pipeline.data_loader import build_data, validate_data_dir

    model_cfgs = [build_config(entry) for entry in experiment_cfg.models]
    data_path = experiment_cfg.ensemble.get("data_path")
    split_loaders = []
    for model_cfg, entry in zip(model_cfgs, experiment_cfg.models):
        source_path = entry.get("data_path", data_path or model_cfg.paths.data_dir)
        source_path = Path(source_path)
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        model_cfg.paths.data_dir = source_path
        validate_data_dir(source_path)
        split_loaders.append(build_data(model_cfg, "spectral"))
    return model_cfgs, tuple(
        SynchronizedEnsembleLoader([loaders[index] for loaders in split_loaders], shuffle=index == 0)
        for index in range(3)
    )


def _load_backbones(experiment_cfg: DictConfig) -> list[ConfigurableSpectralModel]:
    from src.experiments.ensemble3models.train_3_models import ROOT, build_config
    from src.experiments.ensemble3models.train_head import _resolve_backbone_dirs
    from src.models.e3nn.configurable_spectral import ConfigurableSpectralModel
    from src.models.e3nn.ensemble import best_ckpt, load_model

    model_cfgs = [build_config(entry) for entry in experiment_cfg.models]
    device = torch.device("cpu")
    directories = _resolve_backbone_dirs(experiment_cfg)
    models = []
    for model_cfg, directory in zip(model_cfgs, directories):
        if not directory.is_absolute():
            directory = ROOT / model_cfg.paths.model_checkpoint / directory
        models.append(load_model(best_ckpt(directory), device, ConfigurableSpectralModel))
    return models


def _suggest_head(trial: optuna.Trial) -> dict:
    width_choices = {
        "linear": (),
        "narrow": (128,),
        "baseline": (256,),
        "wide": (512,),
        "deep": (256, 128),
        "wide_deep": (512, 256),
    }
    name = trial.suggest_categorical("head_shape", tuple(width_choices))
    return {
        "head_widths": width_choices[name],
        "head_dropout": trial.suggest_float("head_dropout", 0.0, 0.5),
        "feature_noise": trial.suggest_float("feature_noise", 0.0, 0.5),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
    }


def _make_model(
    trial: optuna.Trial,
    base_backbones,
    train_loader,
    num_classes: int,
    loss_cfg,
    stage: str,
    epochs: int,
) -> StackedHead:
    from src.experiments.ensemble3models.train_head import StackedHead

    params = _suggest_head(trial)
    backbones = copy.deepcopy(base_backbones)
    class_counts = torch.bincount(train_loader.y, minlength=num_classes)
    return StackedHead(
        backbones,
        num_classes,
        params["learning_rate"],
        params["weight_decay"],
        unfreeze_epoch=epochs + 1 if stage == "head" else 0,
        loss_cfg=loss_cfg,
        class_counts=class_counts,
        feature_noise=params["feature_noise"],
        backbone_lr_scale=trial.suggest_float("backbone_lr_scale", 0.01, 0.3, log=True)
        if stage == "whole"
        else 0.0,
        head_widths=params["head_widths"],
        head_dropout=params["head_dropout"],
    )


def tune(experiment_cfg: DictConfig, args: argparse.Namespace) -> optuna.Study:
    set_seed(args.seed)
    _, (train_loader, val_loader, test_loader) = _build_loaders(experiment_cfg)
    backbones = _load_backbones(experiment_cfg)
    ensemble_cfg = experiment_cfg.ensemble
    num_classes = int(
        torch.cat((train_loader.y, val_loader.y, test_loader.y)).max().item() + 1
    )
    study_name = args.study_name or f"{experiment_cfg.experiment_number}-{args.stage}"
    args.storage.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{args.storage.resolve()}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )

    def objective(trial: optuna.Trial) -> float:
        trial_seed = args.seed + trial.number
        set_seed(trial_seed)
        train_loader.generator.manual_seed(trial_seed)
        model = _make_model(
            trial,
            backbones,
            train_loader,
            num_classes,
            ensemble_cfg.get("loss"),
            args.stage,
            args.epochs,
        )
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator="auto",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=5)],
            gradient_clip_val=ensemble_cfg.get("gradient_clip_val"),
        )
        trainer.fit(model, train_loader, val_loader)
        score = trainer.callback_metrics.get("val_macro_recall")
        if score is None:
            raise RuntimeError("The stacked head did not log val_macro_recall.")
        return float(score.detach().cpu())

    study.optimize(objective, n_trials=args.n_trials)
    result = {
        "stage": args.stage,
        "experiment": experiment_cfg.experiment_number,
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
    }
    output = args.storage.with_suffix(f".{args.stage}.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return study


def train_best(experiment_cfg: DictConfig, args: argparse.Namespace, study: optuna.Study):
    best = study.best_trial.params
    ensemble_cfg = experiment_cfg.ensemble
    shape_map = {
        "linear": (),
        "narrow": (128,),
        "baseline": (256,),
        "wide": (512,),
        "deep": (256, 128),
        "wide_deep": (512, 256),
    }
    ensemble_cfg.head_widths = shape_map[best["head_shape"]]
    ensemble_cfg.head_dropout = best["head_dropout"]
    ensemble_cfg.feature_noise = best["feature_noise"]
    ensemble_cfg.learning_rate = best["learning_rate"]
    ensemble_cfg.weight_decay = best["weight_decay"]
    ensemble_cfg.backbone_lr_scale = best.get("backbone_lr_scale", 0.0)
    ensemble_cfg.unfreeze_epoch = args.epochs + 1 if args.stage == "head" else 0
    from src.experiments.ensemble3models.train_head import run_training

    run_training(experiment_cfg)


def main():
    args = _arguments()
    experiment_cfg = _load_experiment(args)
    study = tune(experiment_cfg, args)
    if args.train_best:
        train_best(experiment_cfg, args, study)


if __name__ == "__main__":
    main()
