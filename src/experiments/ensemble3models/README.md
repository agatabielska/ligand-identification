# Ensemble 3-Models Pipeline Guide

Quick reference for running the deterministic 4-step spectral ensemble workflow
(`config.yaml` + `hpo_search_space.yaml` + `run_pipeline.py`) and scheduling it
in `tmux` after another GPU job finishes.

---

## Schedule in `tmux` After Another GPU Run Finishes

### 1. Create a `tmux` session

```bash
tmux new -s ensemble
```

### 2. Wait for the GPU to become free, then launch all 4 steps

Replace `WAIT_PID` with the PID you want to wait on (or leave it empty `WAIT_PID=""`
to wait only on GPU idle):

```bash
cd /home/abielska/ligand-identification
mkdir -p logs

WAIT_PID=190290   # set to "" if you only want to wait on nvidia-smi

while { [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; } || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  echo "[$(date)] Waiting for GPU to become free..."
  sleep 30
done
sleep 60
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  echo "[$(date)] Another GPU job started; continuing to wait..."
  sleep 30
done

echo "[$(date)] GPU is free — starting ensemble pipeline!"
uv run python -m src.experiments.ensemble3models.run_pipeline \
  --experiments all \
  --run-tag v1 \
  --dataset-family unthresholded_transform_probabilistic \
  --n-trials 100 \
  --seed 42 \
  --wandb-step1-backbones-project ensemble-step1-backbones \
  --wandb-step1-head-project ensemble-step1-head \
  --wandb-step3-project ensemble-step3-head-hpo \
  --wandb-step4-project ensemble-step4-final \
  2>&1 | tee -a logs/ensemble_v1.log
```

### 3. Detach and monitor

- **Detach without stopping**: press `Ctrl-b`, then `d`
- **Reattach**: `tmux attach -t ensemble`
- **Follow log from another terminal**: `tail -f logs/ensemble_v1.log`
- **List sessions**: `tmux ls`

---

## What the Pipeline Runs

1. **Step 1 — Architecture Comparison (`train` -> `val` only, no `test` leakage)**
   - Trains 3 spectral backbones (`train_3_models.py`, logged to `ensemble-step1-backbones`) and default head (`train_head.py`, logged to `ensemble-step1-head`) for each selected experiment in `config.yaml` (`experiment1`–`experiment28`, including disjoint `500 / 1000 / 1500 / 2000` pt datasets).
   - Saves per-backbone `train_summary.json` (best epoch by unweighted `val_loss` + LR trace) and `head_val_summary.json` (default head + zero-head baseline metrics).
2. **Step 2 — Architecture Selection (`select_best.py`)**
   - Ranks all Step 1 runs by unweighted `val_loss` and picks the winner automatically (`checkpoints/<run-tag>-step2-ranking.json`).
3. **Step 3 — Head Optimization (`optuna_tune.py --tune-only`)**
   - Minimizes unweighted `val_loss` on `train` -> `val` in `ensemble-step3-head-hpo`.
   - Search space and on/off toggles live in `hpo_search_space.yaml` (`unfreeze_epoch`, `label_smoothing` in `[0.0, 0.15]`, `calibrated_moe`, `res_mlp`/`swiglu`, `use_cross_expert_attn`, `use_zernike_moments`, `use_shape_descriptors`, `calibrate_backbones`, `fusion_space`, `backbone_dropout`, `use_soft_rank`, `use_mixup`).
   - Writes ON-vs-OFF ablation summary and parameter importances to `checkpoints/<study-name>/ablation_report.json`.
4. **Step 4 — Final Retrain (`train+val`) & Test Verification (`optuna_tune.py --skip-hpo`)**
   - Retrains all 3 base models on `train+val` for their exact best `val_loss` epochs, retrains the tuned head (with winning `unfreeze_epoch` & replayed LR schedule) on `train+val` for **exactly** the best epoch found in Step 3, and evaluates **once** on `test` in `ensemble-step4-final`.

---

## Useful Variants

- **Run a subset of experiments**:
  ```bash
  uv run python -m src.experiments.ensemble3models.run_pipeline \
    --experiments experiment1 experiment16 experiment26 experiment27 \
    --run-tag v1 --n-trials 100 --seed 42
  ```
- **Preview commands without running**: add `--dry-run`
- **Resume an interrupted run**: re-run the exact same command (completed Step 1 runs are automatically skipped, and the Optuna SQLite DB resumes).
- **Two-pass ablation workflow**:
  1. Run 60–80 trials with `--tune-only` and check `checkpoints/<study-name>/ablation_report.json`.
  2. Set unhelpful toggles to `enabled: false` in `hpo_search_space.yaml`.
  3. Re-run Step 3 (50–60 focused trials) + Step 4 with a new `--study-name`.
