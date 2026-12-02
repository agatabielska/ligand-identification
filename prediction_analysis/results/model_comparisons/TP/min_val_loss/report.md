# TP model comparison (min_val_loss)

Compared 3 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 72.290% | 38.389% | 39.365% | 2.233 |
| MinkLoc | 66.026% | 38.489% | 38.038% | 3.849 |
| radialCNN | 61.502% | 25.205% | 25.240% | 2.901 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 9TY | 24 | 50.0% | 2.4 | 0.0% | 5.5 | +50.0% |
| PCG | 12 | 41.7% | 9.5 | 0.0% | 7.8 | +41.7% |
| PQN | 13 | 46.2% | 8.0 | 7.7% | 14.8 | +38.5% |
| AGS | 73 | 53.4% | 3.8 | 16.4% | 4.0 | +37.0% |
| FES | 92 | 66.3% | 4.5 | 29.3% | 3.6 | +37.0% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LPE | 15 | 26.7% | 6.3 | 46.7% | 10.7 | -20.0% |
| 2MR | 21 | 85.7% | 1.6 | 95.2% | 1.1 | -9.5% |
| CA | 180 | 22.2% | 2.4 | 30.6% | 2.1 | -8.3% |
| 9Z9 | 14 | 21.4% | 4.4 | 28.6% | 4.1 | -7.1% |
| C14 | 32 | 15.6% | 11.7 | 21.9% | 9.6 | -6.2% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 9TY | 24 | 50.0% | 2.4 | 0.0% | 5.7 | +50.0% |
| DGD | 11 | 36.4% | 2.6 | 9.1% | 9.3 | +27.3% |
| ZN | 140 | 22.9% | 2.9 | 0.0% | 3.0 | +22.9% |
| LPE | 15 | 26.7% | 6.3 | 6.7% | 9.3 | +20.0% |
| GLY | 5 | 20.0% | 7.8 | 0.0% | 8.0 | +20.0% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GDP | 297 | 22.2% | 9.9 | 87.9% | 1.5 | -65.7% |
| F3S | 12 | 33.3% | 15.2 | 91.7% | 1.2 | -58.3% |
| PEB | 49 | 22.4% | 3.4 | 77.6% | 1.3 | -55.1% |
| CMP | 16 | 25.0% | 4.3 | 62.5% | 2.4 | -37.5% |
| NAI | 42 | 52.4% | 1.8 | 88.1% | 1.2 | -35.7% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LPE | 15 | 46.7% | 10.7 | 6.7% | 9.3 | +40.0% |
| 9Z9 | 14 | 28.6% | 4.1 | 14.3% | 6.1 | +14.3% |
| LBN | 23 | 8.7% | 36.7 | 0.0% | 22.0 | +8.7% |
| PIO | 26 | 11.5% | 28.8 | 3.8% | 14.6 | +7.7% |
| PCW | 34 | 14.7% | 16.4 | 8.8% | 16.4 | +5.9% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GDP | 297 | 1.0% | 6.0 | 87.9% | 1.5 | -86.9% |
| PEB | 49 | 8.2% | 7.3 | 77.6% | 1.3 | -69.4% |
| PQN | 13 | 7.7% | 14.8 | 76.9% | 3.1 | -69.2% |
| CMP | 16 | 0.0% | 5.2 | 62.5% | 2.4 | -62.5% |
| NAP | 13 | 0.0% | 19.2 | 61.5% | 1.9 | -61.5% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +4.525% | +0.948 | 1652 | 1056 |
| MinkLoc | spectral-2k | -6.263% | +1.616 | 834 | 1659 |
| radialCNN | spectral-2k | -10.788% | +0.668 | 476 | 1897 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
