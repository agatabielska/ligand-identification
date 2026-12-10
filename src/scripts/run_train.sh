#!/bin/bash
#SBATCH -p hgx
#SBATCH -w hgx2
#SBATCH -n1
#SBATCH -A inz_cryoem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/slurm-%j.out

set -euo pipefail

export RUN_TAG="${RUN_TAG:-v1}"
export DATASET_FAMILY="${DATASET_FAMILY:-unthresholded_transform_probabilistic}"
export SEED="${SEED:-42}"
export FIRST_EXPERIMENT="${FIRST_EXPERIMENT:-1}"
export LAST_EXPERIMENT="${LAST_EXPERIMENT:-28}"
export N_TRIALS="${N_TRIALS:-50}"

export WANDB_STEP1_BASE="${WANDB_STEP1_BASE:-ensemble-step1-backbones}"
export WANDB_STEP1_HEAD="${WANDB_STEP1_HEAD:-ensemble-step1-head}"
export WANDB_STEP3_HPO="${WANDB_STEP3_HPO:-ensemble-step3-head-hpo}"
export WANDB_STEP4_FINAL="${WANDB_STEP4_FINAL:-ensemble-step4-final}"

# Run all 4 steps (Step 1 sweep -> Step 2 best selection -> Step 3 Optuna HPO -> Step 4 final train+val -> test).
uv run python -m src.experiments.ensemble3models.run_pipeline \
  --first "${FIRST_EXPERIMENT}" \
  --last "${LAST_EXPERIMENT}" \
  --run-tag "${RUN_TAG}" \
  --dataset-family "${DATASET_FAMILY}" \
  --seed "${SEED}" \
  --n-trials "${N_TRIALS}" \
  --objective loss \
  --wandb-step1-backbones-project "${WANDB_STEP1_BASE}" \
  --wandb-step1-head-project "${WANDB_STEP1_HEAD}" \
  --wandb-step3-project "${WANDB_STEP3_HPO}" \
  --wandb-step4-project "${WANDB_STEP4_FINAL}"
