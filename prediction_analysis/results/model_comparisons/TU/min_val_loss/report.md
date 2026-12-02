# TU model comparison (min_val_loss)

Compared 3 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 73.740% | 42.095% | 42.877% | 2.220 |
| MinkLoc | 65.024% | 38.046% | 37.529% | 3.692 |
| radialCNN | 57.076% | 16.942% | 16.561% | 3.346 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| HEA | 8 | 75.0% | 3.1 | 0.0% | 9.5 | +75.0% |
| HIC | 22 | 90.9% | 3.3 | 18.2% | 15.2 | +72.7% |
| FES | 92 | 72.8% | 3.1 | 8.7% | 4.9 | +64.1% |
| 6EU | 13 | 100.0% | 1.0 | 38.5% | 3.8 | +61.5% |
| HEM | 90 | 77.8% | 2.0 | 16.7% | 4.0 | +61.1% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LUT | 14 | 21.4% | 4.2 | 50.0% | 5.3 | -28.6% |
| NAG | 4480 | 89.9% | 1.2 | 96.8% | 1.1 | -6.9% |
| SPO | 20 | 10.0% | 9.7 | 15.0% | 3.2 | -5.0% |
| GTP | 589 | 56.5% | 4.2 | 61.1% | 2.9 | -4.6% |
| BCR | 67 | 52.2% | 2.1 | 55.2% | 2.6 | -3.0% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GLY | 5 | 60.0% | 1.6 | 0.0% | 7.4 | +60.0% |
| 9TY | 24 | 37.5% | 2.1 | 0.0% | 8.2 | +37.5% |
| PEE | 52 | 57.7% | 7.1 | 38.5% | 3.9 | +19.2% |
| DGD | 11 | 36.4% | 3.8 | 18.2% | 8.2 | +18.2% |
| D12 | 12 | 16.7% | 15.4 | 0.0% | 14.5 | +16.7% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GDP | 297 | 16.2% | 6.8 | 89.9% | 1.3 | -73.7% |
| CMP | 16 | 6.2% | 5.1 | 62.5% | 2.0 | -56.2% |
| NAI | 42 | 47.6% | 3.1 | 100.0% | 1.0 | -52.4% |
| SPO | 20 | 10.0% | 9.7 | 60.0% | 2.9 | -50.0% |
| F3S | 12 | 41.7% | 3.4 | 91.7% | 1.1 | -50.0% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| K | 54 | 22.2% | 5.6 | 18.5% | 3.5 | +3.7% |
| C14 | 32 | 9.4% | 11.3 | 6.2% | 6.8 | +3.1% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NAI | 42 | 2.4% | 7.4 | 100.0% | 1.0 | -97.6% |
| F3S | 12 | 0.0% | 5.7 | 91.7% | 1.1 | -91.7% |
| GDP | 297 | 7.4% | 6.4 | 89.9% | 1.3 | -82.5% |
| HIC | 22 | 18.2% | 15.2 | 86.4% | 1.4 | -68.2% |
| HEM | 90 | 16.7% | 4.0 | 84.4% | 1.6 | -67.8% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +7.949% | +0.346 | 2102 | 1055 |
| MinkLoc | spectral-2k | -8.715% | +1.472 | 757 | 1905 |
| radialCNN | spectral-2k | -16.664% | +1.126 | 426 | 2621 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
