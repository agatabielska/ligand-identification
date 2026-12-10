# Ligand identification

## Setup

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then
install the project dependencies:

```bash
uv sync
```

The default configuration expects this dataset layout:

```text
data/unthresholded_transform_probabilistic/
├── train/
├── val/
└── test/
```

## Prepare data

Download and preprocess the Cryo-EM blobs:

```bash
./src/scripts/download_cryoem_blobs.sh
uv run -m src.scripts.preprocess \
  --raw-data-dir cryoem_blobs \
  --output-folder data/thresholded \
  --transform-stack probabilistic
```

For unthresholded blobs:

```bash
uv run -m src.scripts.trim_unthresholded
uv run -m src.scripts.preprocess \
  --raw-data-dir NoThresholdBlobs \
  --output-folder data/unthresholded \
  --transform-stack probabilistic
```

## Train one model

The default command trains the strict 2,000-point spectral model:

```bash
uv run -m src.scripts.train
```

Change model and training values in the YAML files under `configs/` before
starting a run. The command remains:

```bash
uv run -m src.scripts.train
```

Train the complete-input scalar variant:

```bash
uv run -m src.scripts.train --config-name config_global_statistics_e3nn
```

Train the Clifford model:

```bash
uv run -m src.scripts.train model=clifford
```

Check available configuration values:

```bash
uv run -m src.scripts.train --help
```

## Train the three-model ensemble (4-step workflow)

All ensemble experiments live in one unified config:
`src/experiments/ensemble3models/config.yaml` (`experiment1`–`experiment28`,
including disjoint `500 / 1000 / 1500 / 2000` point datasets). You can switch
dataset families, seeds, loss settings, or Step 1 default head parameters directly
in that YAML file or via Hydra CLI overrides.

### Step 0: Prepare disjoint 500 / 1000 / 1500 / 2000pt datasets

Copies any missing raw files from `/home/data/NoThresholdBlobs` into
`data/NoThresholdBlobs` (copy only, never move), reproduces the exact 79-class
`main`/`ajurga` split, samples strictly disjoint probabilistically-weighted
point clouds per ligand across 500, 1000, 1500, and 2000 points (preserving
smaller ligands with minimal-overlap fallback), and verifies 100% file/folder
identity against `/home/ajurga/ligand-identification/data/unthresholded_transform_probabilistic_2000pts`:

```bash
uv run python -m src.scripts.preprocess_multires_disjoint --seed 42
```

### One-command full pipeline (Steps 1 -> 2 -> 3 -> 4)

Run the entire workflow—Step 1 architecture sweep (`train` -> `val`), Step 2
automatic selection by `val_loss`, Step 3 Optuna head tuning (including
`unfreeze_epoch`), and Step 4 exact-epoch `train+val` retrain + `test`
evaluation—in **one command**, with each stage logged to its own W&B project
(configured in `config.yaml` under `wandb:` or via CLI flags):

```bash
uv run python -m src.experiments.ensemble3models.run_pipeline \
  --experiments all \
  --run-tag v1 \
  --dataset-family unthresholded_transform_probabilistic \
  --n-trials 50 \
  --seed 42 \
  --wandb-step1-backbones-project ensemble-step1-backbones \
  --wandb-step1-head-project ensemble-step1-head \
  --wandb-step3-project ensemble-step3-head-hpo \
  --wandb-step4-project ensemble-step4-final
```

You can also run a subset (`--experiments experiment1 experiment25 experiment26`
or `--first 17 --last 28`), preview commands with `--dry-run`, or resume
automatically (already-finished Step 1 runs are skipped).

### Step 1: Compare architectures (`train` -> `val` only, no `test` leakage)

Train the three backbones and default ensemble head for each candidate
architecture (`train.evaluate_test=false` keeps `test` strictly untouched and
logs all epoch-level validation metrics—`val_loss`, `val_acc`, `val_mean_rank`,
`val_micro_precision`, `val_macro_precision`, `val_macro_recall`,
`val_brier_score`, `val_top10_acc`, plus zero-head ensemble baseline—to W&B):

```bash
for n in $(seq 1 28); do
  experiment="experiment${n}"
  run_id="${experiment}-v1"
  uv run python -m src.experiments.ensemble3models.train_3_models \
    --experiment-number "$experiment" \
    --run-id "$run_id" \
    dataset_family=unthresholded_transform_probabilistic \
    seed=42
  uv run python -m src.experiments.ensemble3models.train_head \
    --experiment-number "$experiment" \
    --run-id "$run_id" \
    dataset_family=unthresholded_transform_probabilistic \
    seed=42
done
```

### Step 2: Select the best architecture by `val_loss`

```bash
uv run python -m src.experiments.ensemble3models.select_best
```

This ranks all completed Step 1 runs by unweighted `val_loss` and prints the
ready-to-run Step 3 command for the winning experiment.

### Step 3 & Step 4: Optimize the head (with `unfreeze_epoch`) and run final `train+val` -> `test`

Step 3 runs Optuna on `train` -> `val` minimizing unweighted `val_loss`
(tuning head architecture, `unfreeze_epoch`, `backbone_lr_scale`, CE
`label_smoothing` in `[0.0, 0.15]`, regularization, and scheduler), logging
every epoch and all metrics to W&B and recording each trial's exact best epoch
and LR trace.

Step 4 automatically retrains all three base models from scratch on `train+val`
for their exact best `val_loss` epochs (read from Step 1's `train_summary.json`),
then retrains the winning head (with best parameters including `unfreeze_epoch`
and replayed LR schedule) on `train+val` for **exactly** the best epoch found
in Step 3, and evaluates **once** on `test`:

```bash
uv run python -m src.experiments.ensemble3models.optuna_tune \
  --experiment-number experiment26 \
  --run-id experiment26-v1 \
  --study-name optimize_head_experiment26_v1 \
  --objective loss \
  --n-trials 50 \
  --seed 42 \
  --wandb-project head-optim
```

Pass `--tune-only` to run only Step 3, or `--skip-hpo` to re-run only Step 4
from an existing study database. All stages use `deterministic=True` and seeded
generators so repeated runs with the same `--seed` produce identical results.

## Point-count experiment

Compares 2k / 4k / 10k / 25k points per blob, with global features
(`model=spectral`) and without (`model=spectral_no_globals`, which is
`spectral.yaml` with `use_globals: none`).

```bash
# 1. preprocess all point counts
for N in 2000 4000 10000 25000; do
  uv run -m src.scripts.preprocess --raw-data-dir NoThresholdBlobs \
    --output-folder data/unthresholded --transform-stack probabilistic --max-points $N
done

# 2. train (10k+: data kept in CPU RAM; 25k: smaller batch)
for N in 2000 4000 10000 25000; do
  for M in spectral spectral_no_globals; do
    BS=256; GPU=true
    [ $N -ge 10000 ] && GPU=false
    [ $N -eq 25000 ] && BS=64
    uv run -m src.scripts.train model=$M data.max_points=$N \
      paths.data_dir=data/unthresholded_transform_probabilistic_${N}pts \
      machine.batch_size=$BS machine.use_gpu_loader=$GPU \
      wandb.run_name=${M}_${N}pts
  done
done

```

## Run spectral experiments

Run selected strict 2,000-point presets:

```bash
uv run -m src.experiments.spectral_experiments \
  --only r1_gall_bn,r2_bn_m32d,r3_bn_m32t \
  --seeds 1 \
  --force
```

Run the complete preset set:

```bash
uv run -m src.experiments.spectral_experiments --force
```

Results are written to `results/best_e2e/`. The runner prints individual
metrics and validation-selected `POOL all` and `POOL top3` ensemble metrics.

For larger GPU-oriented models while keeping exactly 2,000 points:

```bash
uv run -m src.experiments.gpu_scaling_experiments \
  --preset baseline,head-wide,head-deep,mix48,mix64 \
  --batch-size 256 \
  --epochs 20 \
  --force
```

The sweep starts from the measured `r3_bn_m32t` configuration and expands one
capacity axis at a time. Available presets include wider/deeper heads,
additional channel mixing, more radial shells, and a third input channel.
Results are written to `results/gpu_scaling_2000/`.

## Evaluate a checkpoint ensemble

The checkpoint ensemble evaluator expects run directories below `checkpoints/`,
each containing `model-*.ckpt` files:

```bash
uv run -m src.models.e3nn.ensemble \
  model=spectral \
  +arch=spectral \
  +select=acc \
  '+runs=[run_directory_1,run_directory_2]'
```

Use only checkpoints produced by the same configurable spectral model family.

To reuse saved strict-protocol experiment outputs without retraining:

```bash
uv run -m src.experiments.spectral_experiments --report-only
```

The complete-input scalar protocol can also be ensembled. Run it with
different seeds by changing `random_seed` in
`configs/config_global_statistics_e3nn.yaml`; each run is saved under
`results/raw_npz_scalars/`. Then report the saved ensemble with:

```bash
uv run -m src.experiments.spectral_experiments \
  --report-only \
  --output-dir results/raw_npz_scalars
```

## Visualize blobs

```bash
uv run streamlit run src/visualizations/blob_visualization.py
```