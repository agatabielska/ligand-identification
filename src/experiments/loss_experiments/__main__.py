"""Run the stacked-head loss comparison experiment."""

import hydra
from omegaconf import DictConfig, OmegaConf

from src.experiments.ensemble3models.train_head import run_training
from src.utils.set_seed import set_seed


@hydra.main(config_path=".", config_name="config", version_base=None)
def main(cfg: DictConfig):
    for loss_cfg in cfg.losses:
        run_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        run_cfg.ensemble.loss = loss_cfg
        run_cfg.ensemble.name = f"{cfg.ensemble.name}-{loss_cfg.name}"
        set_seed(cfg.get("seed", 0))
        results = run_training(run_cfg)
        print(f"{loss_cfg.name}: {results}")


if __name__ == "__main__":
    main()
