#!/usr/bin/env bash
# Wait until an optional PID exits and the GPU stays idle for 60s,
# then run the full 4-step 3-model ensemble pipeline.
#
# Usage (inside tmux):
#   ./src/experiments/ensemble3models/run_when_gpu_free.sh [WAIT_PID]

set -euo pipefail

cd /home/abielska/ligand-identification
mkdir -p logs

WAIT_PID="${1:-}"
RUN_TAG="${RUN_TAG:-v1}"
DATASET_FAMILY="${DATASET_FAMILY:-unthresholded_transform_probabilistic}"
N_TRIALS="${N_TRIALS:-100}"
SEED="${SEED:-42}"
EXPERIMENTS="${EXPERIMENTS:-all}"
LOG_FILE="logs/ensemble_${RUN_TAG}.log"

gpu_busy() {
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]
}

pid_alive() {
  [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null
}

echo "[$(date)] Watching GPU (WAIT_PID=${WAIT_PID:-none}) -> will log to ${LOG_FILE}"

while pid_alive || gpu_busy; do
  echo "[$(date)] Waiting for GPU to become free..."
  sleep 30
done

echo "[$(date)] GPU appears idle; confirming for 60s..."
sleep 60

while gpu_busy; do
  echo "[$(date)] Another GPU job started; continuing to wait..."
  sleep 30
done

echo "[$(date)] GPU is free — starting 4-step ensemble pipeline!"

# shellcheck disable=SC2086
uv run python -m src.experiments.ensemble3models.run_pipeline \
  --experiments ${EXPERIMENTS} \
  --run-tag "${RUN_TAG}" \
  --dataset-family "${DATASET_FAMILY}" \
  --n-trials "${N_TRIALS}" \
  --seed "${SEED}" \
  --wandb-step1-backbones-project "${WANDB_STEP1_BASE:-ensemble-step1-backbones}" \
  --wandb-step1-head-project "${WANDB_STEP1_HEAD:-ensemble-step1-head}" \
  --wandb-step3-project "${WANDB_STEP3_HPO:-ensemble-step3-head-hpo}" \
  --wandb-step4-project "${WANDB_STEP4_FINAL:-ensemble-step4-final}" \
  2>&1 | tee -a "${LOG_FILE}"
