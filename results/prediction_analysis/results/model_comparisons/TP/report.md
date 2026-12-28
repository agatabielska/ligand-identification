# TP model comparison

Compared 2 model runs on the same 12,448 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 73.313% | 46.911% | 46.400% | 1.950 |
| radialCNN | 64.524% | 29.795% | 30.690% | 2.423 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP-like | 8 | 62.5% | 2.2 | 50.0% | 1.8 | +12.5% |
| UNL | 108 | 24.1% | 3.7 | 14.8% | 5.1 | +9.3% |
| GLU-like | 22 | 36.4% | 7.3 | 27.3% | 5.2 | +9.1% |
| Y01 | 90 | 57.8% | 3.7 | 48.9% | 2.9 | +8.9% |
| SPM-like | 30 | 23.3% | 9.8 | 16.7% | 6.1 | +6.7% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| TPP-like | 12 | 8.3% | 8.3 | 100.0% | 1.0 | -91.7% |
| PCG-like | 8 | 12.5% | 2.6 | 100.0% | 1.0 | -87.5% |
| SPO-like | 30 | 16.7% | 3.9 | 93.3% | 1.1 | -76.7% |
| LUT | 15 | 20.0% | 3.4 | 93.3% | 1.1 | -73.3% |
| PQN | 11 | 18.2% | 4.5 | 90.9% | 2.8 | -72.7% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| radialCNN | spectral-2k | -8.789% | +0.473 | 548 | 1642 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
