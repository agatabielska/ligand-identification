# TU model comparison

Compared 2 model runs on the same 12,448 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 74.028% | 47.796% | 48.219% | 1.900 |
| radialCNN | 60.765% | 22.604% | 22.737% | 2.730 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 0.0% | 6.9 | 100.0% | 1.0 | -100.0% |
| ALY-like | 5 | 0.0% | 6.0 | 100.0% | 1.0 | -100.0% |
| PQN | 11 | 0.0% | 7.3 | 81.8% | 2.8 | -81.8% |
| HEA | 14 | 7.1% | 3.6 | 85.7% | 1.4 | -78.6% |
| FAD-like | 16 | 0.0% | 9.8 | 75.0% | 3.5 | -75.0% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| radialCNN | spectral-2k | -13.263% | +0.830 | 494 | 2145 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
