"""All-in-one runner for the 4-step 3-model ensemble workflow.

Runs in one command:
  Step 1: Train candidate 3-model ensemble architectures (backbones + default head)
          on ``train`` and evaluate strictly on ``val`` (separate W&B projects for
          Step 1 backbones and Step 1 default head).
  Step 2: Rank all Step 1 runs by unweighted ``val_loss`` and pick the winner.
  Step 3: Optimize the winning architecture's head with Optuna (including
          ``unfreeze_epoch``) minimizing unweighted ``val_loss`` in its own W&B project.
  Step 4: Retrain the 3 base models and tuned head on ``train+val`` for their exact
          best epochs and verify once on ``test`` in the final W&B project.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from src.experiments.ensemble3models.train_3_models import EXPERIMENT_CONFIG


ROOT = Path(__file__).resolve().parents[3]


def _resolve_experiments(args: argparse.Namespace, all_experiments: list[str]) -> list[str]:
    if args.experiments:
        if len(args.experiments) == 1 and args.experiments[0].lower() == "all":
            return all_experiments
        unknown = [e for e in args.experiments if e not in all_experiments]
        if unknown:
            raise ValueError(
                f"Unknown experiment(s): {', '.join(unknown)}. "
                f"Available: {', '.join(all_experiments)}"
            )
        return list(args.experiments)

    if args.first is not None or args.last is not None:
        first = args.first if args.first is not None else 1
        last = args.last if args.last is not None else len(all_experiments)
        selected = [f"experiment{i}" for i in range(first, last + 1)]
        unknown = [e for e in selected if e not in all_experiments]
        if unknown:
            raise ValueError(f"Unknown experiment(s) in range: {', '.join(unknown)}")
        return selected

    return all_experiments


def _run(cmd: list[str], dry_run: bool = False) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"\n>>> {printable}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def _step1_backbones_done(checkpoints_dir: Path, run_id: str, model_names: list[str]) -> bool:
    return all(
        (checkpoints_dir / f"{run_id}-{name}" / "train_summary.json").is_file()
        for name in model_names
    )


def _step1_head_done(checkpoints_dir: Path, run_id: str) -> bool:
    return (checkpoints_dir / run_id / "head_val_summary.json").is_file()


def main() -> None:
    cfg = OmegaConf.load(EXPERIMENT_CONFIG)
    all_experiments = list(cfg.experiments.keys())
    wandb_cfg = cfg.get("wandb", {})
    hpo_cfg = cfg.get("hpo", {})

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        help="Experiment names to run in Step 1 (e.g. experiment1 experiment25) or 'all'.",
    )
    parser.add_argument("--first", type=int, default=None, help="First experiment index (inclusive).")
    parser.add_argument("--last", type=int, default=None, help="Last experiment index (inclusive).")
    parser.add_argument(
        "--run-tag",
        default="v1",
        help="Suffix tag shared by all runs in this sweep (run_id = <experiment>-<run-tag>).",
    )
    parser.add_argument(
        "--dataset-family",
        default=str(cfg.get("dataset_family", "unthresholded_transform_probabilistic")),
        help="Dataset family prefix (e.g. unthresholded_transform_probabilistic).",
    )
    parser.add_argument("--seed", type=int, default=int(cfg.get("seed", 42)))

    # Per-step W&B projects
    parser.add_argument(
        "--wandb-step1-backbones-project",
        default=str(wandb_cfg.get("step1_backbones_project", "ensemble-step1-backbones")),
    )
    parser.add_argument(
        "--wandb-step1-head-project",
        default=str(wandb_cfg.get("step1_head_project", "ensemble-step1-head")),
    )
    parser.add_argument(
        "--wandb-step3-project",
        default=str(wandb_cfg.get("step3_hpo_project", "ensemble-step3-head-hpo")),
    )
    parser.add_argument(
        "--wandb-step4-project",
        default=str(wandb_cfg.get("step4_final_project", "ensemble-step4-final")),
    )

    # Optional training/HPO overrides
    parser.add_argument("--backbone-epochs", type=int, default=None)
    parser.add_argument("--head-epochs", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=int(hpo_cfg.get("n_trials", 50)))
    parser.add_argument("--hpo-epochs", type=int, default=int(hpo_cfg.get("epochs", 50)))
    parser.add_argument("--hpo-patience", type=int, default=int(hpo_cfg.get("patience", 5)))
    parser.add_argument(
        "--objective",
        choices=("loss", "accuracy"),
        default=str(hpo_cfg.get("objective", "loss")),
    )
    parser.add_argument(
        "--study-name",
        default=None,
        help="Optional Optuna study name (defaults to optimize_head_<winner_run_id>).",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=ROOT,
        help="Directory for Optuna SQLite DB.",
    )
    parser.add_argument(
        "--search-space",
        type=Path,
        default=None,
        help="Optional custom Optuna search-space YAML (defaults to hpo_search_space.yaml).",
    )
    parser.add_argument(
        "--use-zero-head",
        action="store_true",
        help="Select Step 2 winner using zero-head val_loss instead of default-head val_loss.",
    )
    parser.add_argument(
        "--skip-step1",
        action="store_true",
        help="Skip Step 1 training and start at Step 2 selection using existing checkpoints.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Do not skip already-completed Step 1 runs (fails if checkpoints exist).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all planned commands without executing them.",
    )
    args = parser.parse_args()

    experiments = _resolve_experiments(args, all_experiments)
    py = sys.executable
    checkpoints_dir = ROOT / "checkpoints"
    run_ids = [f"{exp}-{args.run_tag}" for exp in experiments]

    print("=" * 72)
    print("3-Model Ensemble Full Pipeline (Steps 1 -> 2 -> 3 -> 4)")
    print(f"  Experiments ({len(experiments)}): {', '.join(experiments)}")
    print(f"  Run tag:         {args.run_tag}")
    print(f"  Dataset family:  {args.dataset_family}")
    print(f"  Seed:            {args.seed}")
    print(f"  W&B Step 1 base: {args.wandb_step1_backbones_project}")
    print(f"  W&B Step 1 head: {args.wandb_step1_head_project}")
    print(f"  W&B Step 3 HPO:  {args.wandb_step3_project}")
    print(f"  W&B Step 4 fin:  {args.wandb_step4_project}")
    print("=" * 72, flush=True)

    # ------------------------------------------------------------------ #
    # Step 1: Train candidate architectures on train -> val
    # ------------------------------------------------------------------ #
    if not args.skip_step1:
        for exp, run_id in zip(experiments, run_ids):
            model_names = [m.name for m in cfg.experiments[exp].models]
            common_hydra = [
                f"dataset_family={args.dataset_family}",
                f"seed={args.seed}",
                "train.evaluate_test=false",
                f"wandb.step1_backbones_project={args.wandb_step1_backbones_project}",
                f"wandb.step1_head_project={args.wandb_step1_head_project}",
            ]
            base_hydra = list(common_hydra)
            if args.backbone_epochs is not None:
                base_hydra.append(f"+train.epochs={args.backbone_epochs}")

            if not args.force and _step1_backbones_done(checkpoints_dir, run_id, model_names):
                print(f"[SKIP] Step 1a backbones already complete for {run_id}", flush=True)
            else:
                _run(
                    [
                        py,
                        "-m",
                        "src.experiments.ensemble3models.train_3_models",
                        "--experiment-number",
                        exp,
                        "--run-id",
                        run_id,
                        *base_hydra,
                    ],
                    dry_run=args.dry_run,
                )

            head_hydra = list(common_hydra)
            if args.head_epochs is not None:
                head_hydra.append(f"ensemble.epochs={args.head_epochs}")

            if not args.force and _step1_head_done(checkpoints_dir, run_id):
                print(f"[SKIP] Step 1b default head already complete for {run_id}", flush=True)
            else:
                _run(
                    [
                        py,
                        "-m",
                        "src.experiments.ensemble3models.train_head",
                        "--experiment-number",
                        exp,
                        "--run-id",
                        run_id,
                        *head_hydra,
                    ],
                    dry_run=args.dry_run,
                )

    # ------------------------------------------------------------------ #
    # Step 2: Select best architecture by val_loss
    # ------------------------------------------------------------------ #
    ranking_path = checkpoints_dir / f"{args.run_tag}-step2-ranking.json"
    select_cmd = [
        py,
        "-m",
        "src.experiments.ensemble3models.select_best",
        "--run-ids",
        *run_ids,
        "--json-out",
        str(ranking_path),
    ]
    if args.use_zero_head:
        select_cmd.append("--use-zero-head")
    _run(select_cmd, dry_run=args.dry_run)

    if args.dry_run:
        winner_exp = f"<best_of_{args.run_tag}>"
        winner_run_id = f"<best_run_id_{args.run_tag}>"
    else:
        ranking = json.loads(ranking_path.read_text())
        if not ranking:
            raise RuntimeError(f"Step 2 produced an empty ranking at {ranking_path}")
        winner = ranking[0]
        winner_exp = str(winner["experiment_number"])
        winner_run_id = str(winner["run_id"])
        print(
            f"\n[Step 2 Winner] {winner_run_id} ({winner_exp}) "
            f"with val_loss={winner['val_loss']:.4f}, val_acc={winner['val_acc']:.4f}",
            flush=True,
        )

    study_name = args.study_name or f"optimize_head_{winner_run_id}"
    optuna_common = [
        py,
        "-m",
        "src.experiments.ensemble3models.optuna_tune",
        "--experiment-number",
        winner_exp,
        "--run-id",
        winner_run_id,
        "--dataset-family",
        args.dataset_family,
        "--study-name",
        study_name,
        "--storage-dir",
        str(args.storage_dir),
        "--objective",
        args.objective,
        "--n-trials",
        str(args.n_trials),
        "--epochs",
        str(args.hpo_epochs),
        "--patience",
        str(args.hpo_patience),
        "--seed",
        str(args.seed),
        "--wandb-hpo-project",
        args.wandb_step3_project,
        "--wandb-final-project",
        args.wandb_step4_project,
    ]
    if args.search_space is not None:
        optuna_common.extend(["--search-space", str(args.search_space)])

    # ------------------------------------------------------------------ #
    # Step 3: Optuna head optimization on train -> val
    # ------------------------------------------------------------------ #
    _run([*optuna_common, "--tune-only"], dry_run=args.dry_run)

    # ------------------------------------------------------------------ #
    # Step 4: Final train+val retrain (exact best epochs) & test eval
    # ------------------------------------------------------------------ #
    _run([*optuna_common, "--skip-hpo"], dry_run=args.dry_run)

    print("\nPipeline complete!", flush=True)


if __name__ == "__main__":
    main()
