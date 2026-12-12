<h1 align="center">Ligand identification</h1>
<p align="center">An equivariant e3nn spectral model and a 1D radial-shell CNN, trained with probabilistic sampling and compared with MinkLoc.</p>

## Setup

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and
sync the project dependencies:

```bash
uv sync
```

Preprocessed datasets contain these splits:

```text
data/<dataset>/
├── train/
├── val/
└── test/
```

## Prepare data

### Thresholded data

Download and preprocess the thresholded blobs:

```bash
./src/scripts/download_cryoem_blobs.sh
uv run -m src.scripts.preprocess \
  --raw-data-dir cryoem_blobs \
  --output-folder data/thresholded \
  --transform-stack probabilistic

uv run -m src.scripts.preprocess \
  --raw-data-dir cryoem_blobs \
  --output-folder data/thresholded \
  --transform-stack uniform
```

### Unthresholded probabilistic data

Trim the raw blobs, then preprocess them with probabilistic sampling:

```bash
uv run -m src.scripts.trim_unthresholded
uv run -m src.scripts.preprocess \
  --raw-data-dir NoThresholdBlobs \
  --output-folder data/unthresholded \
  --transform-stack probabilistic
```

For larger UP datasets, pass `--max-points N` during preprocessing and use the matching generated data directory and `data.max_points=N` when training.

## Run training

Run `uv run -m src.scripts.train` with a model preset from
`configs/model/`; train+validation is enabled by default, or use
`train.use_train_val=false` to retain a separate validation split.

Run `bash src/scripts/run_all_trainings.sh` to train radial and spectral queues
concurrently, then export predictions after both finish.

## Ensembles

Ensemble compatible spectral checkpoints from run directories under
`checkpoints/`. The ensemble averages model probabilities and selects its
prior-correction parameter using validation data:

```bash
uv run -m src.models.e3nn.ensemble \
  model=spectral_UP \
  +arch=spectral \
  +select=acc \
  '+runs=[run_directory_1,run_directory_2]'
```

Use `+select=recall` to select by macro recall subject to the validation
accuracy constraint.

## Export predictions

Export predictions from `checkpoints/` directories named like
`radialCNN_TP` or `spectral_UP_10000pts`, each containing one
`final-epoch=*.ckpt`:

```bash
uv run -m src.scripts.evaluate_checkpoints
```

The script writes CSVs to `results/checkpoint_predictions/`, named after the
checkpoint directory. Override the checkpoint, data, or output folders with
`--checkpoints-dir`, `--data-root`, and `--output-dir`.

## Prediction analysis

Analyze all prediction CSVs and write a separate report folder for each:

```bash
uv run python results/prediction_analysis/analyze_checkpoint_predictions.py
```

Reports are saved under `results/prediction_analysis/results/` and include accuracy
and mean true-class rank alongside class performance, confusions, and
confidence. These metrics can favor different runs; lower mean rank is better.
Use repeated `--csv <filename>` options to select inputs.

## Visualization

```bash
uv run streamlit run src/visualizations/blob_visualization.py
```
