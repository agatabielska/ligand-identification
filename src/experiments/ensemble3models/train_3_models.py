from pathlib import Path

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

from src.scripts.train import run_training
from src.utils.experiment_cli import parse_experiment_args
from src.utils.set_seed import set_seed


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
MODEL_CONFIG = ROOT / "configs" / "model" / "spectral_best.yaml"
MACHINE_CONFIG = ROOT / "configs" / "machine" / "hpc.yaml"
EXPERIMENT_CONFIG = Path(__file__).with_name("config.yaml")
EXPERIMENT_ARGS = parse_experiment_args()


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
    selected = OmegaConf.create(OmegaConf.to_container(experiment_cfg, resolve=False))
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
        cfg.paths.data_dir = str((ROOT / data_path).resolve()) if not Path(data_path).is_absolute() else data_path
    if name is not None:
        cfg.wandb.run_name = name

    model_fields = set(OmegaConf.to_container(cfg.model, resolve=True))
    model_values = {key: value for key, value in override.items() if key in model_fields}
    unknown = set(override) - model_fields
    if unknown:
        raise ValueError(f"Unsupported model override(s): {', '.join(sorted(unknown))}")
    tags = [
        f"dataset:{Path(cfg.paths.data_dir).name}",
        f"model:{name or 'unnamed'}",
    ]
    if num_sample_points is not None:
        tags.append(f"points:{num_sample_points}")
    return OmegaConf.merge(cfg, {"model": model_values, "wandb": {"tags": tags}})


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(experiment_cfg: DictConfig) -> None:
    experiment_cfg = select_experiment(
        experiment_cfg, EXPERIMENT_ARGS.experiment_number, EXPERIMENT_ARGS.run_id
    )
    run_id = experiment_cfg.run_id
    print(f"Training ensemble run: {run_id}")
    base_seed = int(experiment_cfg.seed)
    set_seed(base_seed)
    pl.seed_everything(base_seed, workers=True)
    for i, model_cfg in enumerate(experiment_cfg.models):
        cfg = build_config(model_cfg)
        model_seed = base_seed + i
        cfg.seed = model_seed  # used by the data loaders
        set_seed(model_seed)
        pl.seed_everything(model_seed, workers=True)
        cfg.wandb.project = experiment_cfg.wandb.project
        cfg.wandb.experiment = experiment_cfg.wandb.experiment
        
        loss_cfg = OmegaConf.to_container(experiment_cfg.loss, resolve=True)
        per_model_ls = model_cfg.get("label_smoothing")  # raw entry, includes values from the <<: *tNN anchor
        if per_model_ls is not None and loss_cfg.get("name", "baseline") == "baseline":
            loss_cfg["label_smoothing"] = float(per_model_ls)
        cfg.train.loss = OmegaConf.create(loss_cfg)

        cfg.wandb.run_name = f"{run_id}-{cfg.wandb.run_name}"
        cfg.wandb.tags = [
            f"run:{run_id}",
            cfg.wandb.experiment,
            f"seed:{model_seed}",
            *list(cfg.wandb.tags),
        ]
        run_training(cfg)

if __name__ == "__main__":
    main()