# Checkpoint prediction analysis

Run from the repository root to analyze every CSV in
`results/checkpoint_predictions/`:

```bash
uv run python results/prediction_analysis/analyze_checkpoint_predictions.py
```

By default, each CSV gets its own directory under
`results/prediction_analysis/results/<csv-name>/`. To analyze selected files or use
different locations:

```bash
uv run python results/prediction_analysis/analyze_checkpoint_predictions.py \
  --csv final-hpo_2000-spectral-UP_4k.csv \
  --csv final-hpo_2000-spectral-UP_4k-min_val_loss.csv \
  --input-dir results/checkpoint_predictions \
  --output-dir results/prediction_analysis/results
```

Each result directory contains a Markdown report, overall metrics in JSON,
class-level metrics, confusion pairs, highest-confidence errors, confidence
calibration bins, and plots. Mean and median true-class rank measure the model's
ranking of the actual class; the source CSV does not contain full class
probabilities, so calibration is evaluated for the predicted class only.

## Compare models

Compare all recognized model CSVs on identical UP, TP, and TU test sets,
separately for validation-accuracy and validation-loss runs:

```bash
uv run python results/prediction_analysis/compare_checkpoint_models.py
```

Reports are written to `results/prediction_analysis/results/model_comparisons/`, grouped
by dataset and objective. Each report shows the largest class-recall gaps in
both directions for every model pair, with both models' recall and mean
true-class rank for each class. The accompanying `class_discrepancies.csv`
contains every class/pair combination. Comparisons stop if models in a group
do not have matching sample identifiers and true labels.
