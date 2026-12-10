"""Step 1a: Train the three spectral e3nn backbones defined by an experiment."""

from __future__ import annotations

from src.utils.set_seed import set_seed  # noqa: F401 - must precede CUDA init

import re
from pathlib import Path

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

from src.scripts.train import run_training
from src.utils.experiment_cli import parse_experiment_args


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
MODEL_CONFIG = ROOT / "configs" / "model" / "spectral_best.yaml"
MACHINE_CONFIG = ROOT / "configs" / "machine" / "hpc.yaml"
EXPERIMENT_CONFIG = Path(__file__).with_name("config.yaml")
EXPERIMENT_ARGS = None

_PTS_SUFFIX_RE = re.compile(r"_(\d+)pts$")


def infer_max_points(data_path: str | Path, explicit_points: int | None = None) -> int | None:
    """Infer max_points from explicit config or trailing ``_<N>pts`` folder name."""
    if explicit_points is not None:
        return int(explicit_points)
    match = _PTS_SUFFIX_RE.search(Path(data_path).name)
    if match:
        return int(match.group(1))
    return None


def resolve_data_path(data_path: str | Path) -> str:
    path = Path(data_path)
    return str((ROOT / path).resolve()) if not path.is_absolute() else str(path)


def select_experiment(
    experiment_cfg: DictConfig, experiment_number: str, run_id: str | None = None
) -> DictConfig:
    """Select a named ensemble definition and attach its reproducible run ID."""
    if not experiment_number:
        raise ValueError("Provide --experiment-number, for example experiment1.")
    experiments = experiment_cfg.get("experiments", {})
    if experiment_number not in experiments:
        available = ", ".join(experiments.keys())
        raise ValueError(
            f"Unknown experiment {experiment_number!r}; expected one of: {available}"
        )
    container = OmegaConf.to_container(experiment_cfg, resolve=False)
    assert isinstance(container, dict)
    container.pop("hydra", None)
    selected = OmegaConf.create(container)
    selected.pop("experiments")
    selected = OmegaConf.merge(selected, experiments[experiment_number])
    selected.experiment_number = experiment_number
    selected.run_id = run_id or selected.get("run_id") or experiment_number
    return selected


def build_config(model_override: DictConfig) -> DictConfig:
    """Merge one experiment entry into the default spectral e3nn config."""
    override = OmegaConf.to_container(model_override, resolve=True)
    if not isinstance(override, dict):
        raise ValueError("Each entry in models must be a mapping.")

    name = override.pop("name", None)
    data_path = override.pop("data_path", None)
    num_sample_points = override.pop("num_sample_points", None)
    architecture = override.pop("architecture", "spectral")
    if architecture != "spectral":
        raise ValueError(f"{name or 'Model'} must use architecture=spectral.")

    cfg = OmegaConf.merge(
        OmegaConf.load(DEFAULT_CONFIG),
        {"model": OmegaConf.load(MODEL_CONFIG), "machine": OmegaConf.load(MACHINE_CONFIG)},
    )
    if data_path is not None:
        cfg.paths.data_dir = resolve_data_path(data_path)
    if name is not None:
        cfg.wandb.run_name = name

    inferred_points = infer_max_points(cfg.paths.data_dir, num_sample_points)
    if inferred_points is not None:
        cfg.data.max_points = inferred_points

    model_fields = set(OmegaConf.to_container(cfg.model, resolve=True))
    model_values = {key: value for key, value in override.items() if key in model_fields}
    unknown = set(override) - model_fields
    if unknown:
        raise ValueError(f"Unsupported model override(s): {', '.join(sorted(unknown))}")

    lmax = int(model_values.get("lmax", cfg.model.lmax))
    bispec_lmax = int(model_values.get("bispec_lmax", cfg.model.bispec_lmax))
    if bispec_lmax > lmax:
        raise ValueError(
            f"{name or 'Model'}: bispec_lmax ({bispec_lmax}) must be <= lmax ({lmax})."
        )

    tags = [
        f"dataset:{Path(cfg.paths.data_dir).name}",
        f"model:{name or 'unnamed'}",
    ]
    if inferred_points is not None:
        tags.append(f"points:{inferred_points}")
    return OmegaConf.merge(cfg, {"model": model_values, "wandb": {"tags": tags}})


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(experiment_cfg: DictConfig) -> None:
    args = EXPERIMENT_ARGS or parse_experiment_args()
    experiment_cfg = select_experiment(
        experiment_cfg, args.experiment_number, args.run_id
    )
    run_id = experiment_cfg.run_id
    print(f"Training ensemble backbones for run: {run_id}")
    base_seed = int(experiment_cfg.seed)
    set_seed(base_seed)
    pl.seed_everything(base_seed, workers=True)

    evaluate_test = bool(OmegaConf.select(experiment_cfg, "train.evaluate_test", default=False))
    dataset_family = OmegaConf.select(experiment_cfg, "dataset_family", default=None)

    for i, model_cfg in enumerate(experiment_cfg.models):
        cfg = build_config(model_cfg)
        model_seed = base_seed + i
        cfg.seed = model_seed
        cfg.train.evaluate_test = evaluate_test
        if OmegaConf.select(experiment_cfg, "train.epochs", default=None) is not None:
            cfg.train.epochs = int(experiment_cfg.train.epochs)
        set_seed(model_seed)
        pl.seed_everything(model_seed, workers=True)

        cfg.wandb.project = str(
            OmegaConf.select(
                experiment_cfg,
                "wandb.step1_backbones_project",
                default=experiment_cfg.wandb.project,
            )
            or experiment_cfg.wandb.project
        )
        cfg.wandb.experiment = experiment_cfg.wandb.experiment

        loss_cfg = OmegaConf.to_container(experiment_cfg.loss, resolve=True)
        per_model_ls = model_cfg.get("label_smoothing")
        if per_model_ls is not None and loss_cfg.get("name", "baseline") == "baseline":
            loss_cfg["label_smoothing"] = float(per_model_ls)
        cfg.train.loss = OmegaConf.create(loss_cfg)

        cfg.wandb.run_name = f"{run_id}-{cfg.wandb.run_name}"
        extra_tags = [
            f"run:{run_id}",
            cfg.wandb.experiment,
            f"seed:{model_seed}",
            "step1-backbone",
        ]
        if dataset_family:
            extra_tags.append(f"family:{dataset_family}")
        cfg.wandb.tags = [*extra_tags, *list(cfg.wandb.tags)]
        run_training(cfg)


if __name__ == "__main__":
    EXPERIMENT_ARGS = parse_experiment_args()
    main()
