# TU model comparison (val_acc)

Compared 3 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 75.061% | 42.693% | 44.818% | 2.814 |
| MinkLoc | 67.021% | 37.405% | 36.669% | 4.255 |
| radialCNN | 57.425% | 19.755% | 19.699% | 3.322 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| IMP | 21 | 100.0% | 1.0 | 33.3% | 8.9 | +66.7% |
| 9TY | 24 | 66.7% | 1.8 | 0.0% | 11.5 | +66.7% |
| HEA | 8 | 62.5% | 9.8 | 0.0% | 5.1 | +62.5% |
| FES | 92 | 65.2% | 4.0 | 3.3% | 5.0 | +62.0% |
| HIC | 22 | 63.6% | 4.3 | 9.1% | 13.8 | +54.5% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LUT | 14 | 7.1% | 7.9 | 71.4% | 1.6 | -64.3% |
| 3PH | 8 | 12.5% | 15.8 | 37.5% | 10.1 | -25.0% |
| GDP | 297 | 12.5% | 10.2 | 23.2% | 4.5 | -10.8% |
| LBN | 23 | 4.3% | 34.0 | 13.0% | 35.0 | -8.7% |
| EHZ | 16 | 93.8% | 1.2 | 100.0% | 1.0 | -6.2% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 9TY | 24 | 66.7% | 1.8 | 0.0% | 11.3 | +66.7% |
| DGD | 11 | 54.5% | 10.3 | 27.3% | 20.2 | +27.3% |
| LPE | 15 | 33.3% | 5.3 | 6.7% | 8.2 | +26.7% |
| GLY | 5 | 20.0% | 4.6 | 0.0% | 9.2 | +20.0% |
| EHZ | 16 | 93.8% | 1.2 | 75.0% | 1.4 | +18.8% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| F3S | 12 | 16.7% | 4.8 | 100.0% | 1.0 | -83.3% |
| GDP | 297 | 12.5% | 10.2 | 87.5% | 1.5 | -75.1% |
| HEC | 31 | 38.7% | 8.1 | 87.1% | 1.4 | -48.4% |
| NAI | 42 | 50.0% | 2.8 | 95.2% | 1.1 | -45.2% |
| LUT | 14 | 7.1% | 7.9 | 50.0% | 8.9 | -42.9% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| EHZ | 16 | 100.0% | 1.0 | 75.0% | 1.4 | +25.0% |
| LUT | 14 | 71.4% | 1.6 | 50.0% | 8.9 | +21.4% |
| 2MR | 21 | 90.5% | 1.8 | 85.7% | 1.7 | +4.8% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| F3S | 12 | 0.0% | 6.9 | 100.0% | 1.0 | -100.0% |
| HIC | 22 | 9.1% | 13.8 | 86.4% | 1.6 | -77.3% |
| FES | 92 | 3.3% | 5.0 | 76.1% | 2.0 | -72.8% |
| NAI | 42 | 23.8% | 8.2 | 95.2% | 1.1 | -71.4% |
| GDP | 297 | 23.2% | 4.5 | 87.5% | 1.5 | -64.3% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +9.596% | +0.933 | 2075 | 811 |
| MinkLoc | spectral-2k | -8.040% | +1.442 | 740 | 1799 |
| radialCNN | spectral-2k | -17.636% | +0.509 | 410 | 2733 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
