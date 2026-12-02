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

## Train the three-model ensemble

The ensemble experiment runner trains the three backbone models defined by an
experiment entry. Check the `data_path` values in the YAML first and make sure
all referenced datasets are prepared. The primary `config.yaml` defines
`experiment1` through `experiment21`; `2nd_config.yaml` defines
`experiment8` through `experiment16`.

Rerun every experiment in the primary config with a distinct run ID:

```bash
for n in $(seq 1 21); do
  experiment="experiment${n}"
  uv run python -m src.experiments.ensemble3models.train_3_models \
    --experiment-number "$experiment" \
    --run-id "${experiment}-redo-config"
done
```

Run all experiments in the second config the same way, selecting it with
Hydra's `--config-name` option:

```bash
for n in $(seq 8 16); do
  experiment="experiment${n}"
  uv run python -m src.experiments.ensemble3models.train_3_models \
    --config-name=2nd_config \
    --experiment-number "$experiment" \
    --run-id "${experiment}-redo-2nd-config"
done
```

Each iteration trains all three models. The run IDs keep the resulting W&B runs
and checkpoints from the two configs separate; use a new suffix if you need to
repeat these sweeps without reusing their output directories.

The Optuna head tuner currently reads `config.yaml` and defaults to
`experiment8`. Before starting, make sure its three backbone checkpoints are
available under `checkpoints/<run-id>-model1`, `model2`, and `model3`; the
default run ID is `experiment8-optimized-7`. To start a new 50-trial head
search for that ensemble:

```bash
uv run python -m src.experiments.ensemble3models.optuna_tune \
  --n-trials 50 \
  --study-name optimize_head_ensemble \
  --objective accuracy \
  --experiment-number experiment8 \
  --run-id experiment8-optimized-7 \
  --wandb-project head-optim
```

Choose `--objective accuracy` to maximize validation accuracy (the default), or
`--objective loss` to minimize validation loss. The choice controls Optuna's
study direction, pruning, early stopping, and best-trial selection. A study
database keeps its original direction, so use a different `--study-name` when
switching objectives.

This command saves/continues the Optuna study in
`optimize_head_ensemble.db`, then retrains the base models and final head.
It requires W&B access (`WANDB_API_KEY`) for head and base-model runs. Use a
new study name for a fresh search; Optuna resumes an existing study with the
same name.

Optuna trial, base retrain, and final retrain W&B runs are tagged with
`hpo-trial-<number>`, `objective-accuracy` or `objective-loss`, and
`study-<study-name>`. Each HPO trial run gets its own trial-number tag; the
base-model and final retrain runs use the selected best trial's number, so they
can be filtered together.

## Final ensemble retraining

To finalize trial 79 from `optimize_head_ensemble_trial_01.db`, keep
`--skip-hpo` so the tuned head parameters are loaded, but do not skip base
retraining. Put the database file in the repository root (database files are
Git-ignored):

```bash
uv run python -m src.experiments.ensemble3models.optuna_tune \
  --skip-hpo \
  --study-name optimize_head_ensemble_trial_01 \
  --objective accuracy \
  --base-checkpoint-prefix optimize_head_ensemble_trial_01-final-bases \
  --wandb-project head-optim
```

Match `--objective` to the direction used to create the study database.

Without `--skip-base-retrain`, all three base models are initialized from
scratch and trained on combined train+validation data. Their epoch counts are
selected from the epoch with the highest `val_acc` in each original base
model's W&B history; the corresponding learning-rate schedule is replayed up to
that epoch. The final head also trains on combined train+validation data
without a validation loader. Its epoch count comes from the best epoch recorded
in the selected Optuna trial's per-epoch validation values. Both training
stages then evaluate the test set without using it for model selection.

The base retrain requires W&B access to the original runs and their validation
histories. The head study must contain per-epoch intermediate values (as the
trial 79 study does); otherwise the command reports that head tuning must be
rerun to record the best epoch. The final W&B run logs `test_acc`,
`test_brier_score`, `test_loss`, `test_macro_recall`, `test_mean_rank`, and
`top10_acc`. Ensure `WANDB_API_KEY` is set before running.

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