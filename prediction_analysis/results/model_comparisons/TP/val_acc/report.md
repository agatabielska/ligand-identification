# TP model comparison (val_acc)

Compared 3 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-2k | 74.696% | 46.196% | 46.353% | 3.446 |
| MinkLoc | 65.837% | 37.286% | 37.138% | 3.885 |
| radialCNN | 64.690% | 28.114% | 28.084% | 2.734 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 54.2% | 14.7 | 8.3% | 7.2 | +45.8% |
| DGD | 11 | 45.5% | 4.0 | 0.0% | 16.1 | +45.5% |
| LUT | 14 | 42.9% | 7.8 | 0.0% | 7.1 | +42.9% |
| FME | 73 | 52.1% | 5.1 | 9.6% | 4.5 | +42.5% |
| HEM | 90 | 80.0% | 1.9 | 53.3% | 2.4 | +26.7% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 3PH | 8 | 12.5% | 17.5 | 62.5% | 7.8 | -50.0% |
| GDP | 297 | 12.1% | 14.3 | 47.1% | 2.7 | -35.0% |
| LPE | 15 | 33.3% | 9.7 | 46.7% | 6.3 | -13.3% |
| NAD | 26 | 7.7% | 6.3 | 19.2% | 12.7 | -11.5% |
| MG | 435 | 76.3% | 1.5 | 87.8% | 1.2 | -11.5% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG | 12 | 50.0% | 10.2 | 16.7% | 4.0 | +33.3% |
| KCX | 9 | 33.3% | 6.9 | 11.1% | 4.0 | +22.2% |
| 9TY | 24 | 20.8% | 4.0 | 0.0% | 6.9 | +20.8% |
| GLY | 5 | 20.0% | 6.8 | 0.0% | 6.0 | +20.0% |
| LPE | 15 | 33.3% | 9.7 | 13.3% | 13.0 | +20.0% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GDP | 297 | 12.1% | 14.3 | 88.9% | 1.8 | -76.8% |
| F3S | 12 | 16.7% | 3.8 | 91.7% | 1.2 | -75.0% |
| CMP | 16 | 0.0% | 6.0 | 62.5% | 2.6 | -62.5% |
| PEB | 49 | 22.4% | 4.9 | 63.3% | 1.4 | -40.8% |
| TPP | 16 | 12.5% | 17.1 | 50.0% | 6.6 | -37.5% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LPE | 15 | 46.7% | 6.3 | 13.3% | 13.0 | +33.3% |
| PCG | 12 | 33.3% | 2.8 | 16.7% | 4.0 | +16.7% |
| 3PH | 8 | 62.5% | 7.8 | 50.0% | 8.5 | +12.5% |
| EHZ | 16 | 100.0% | 1.0 | 87.5% | 1.3 | +12.5% |
| KCX | 9 | 22.2% | 5.8 | 11.1% | 4.0 | +11.1% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LUT | 14 | 0.0% | 7.1 | 78.6% | 7.2 | -78.6% |
| F3S | 12 | 16.7% | 4.0 | 91.7% | 1.2 | -75.0% |
| CMP | 16 | 0.0% | 7.0 | 62.5% | 2.6 | -62.5% |
| PEB | 49 | 12.2% | 4.9 | 63.3% | 1.4 | -51.0% |
| TPP | 16 | 0.0% | 11.2 | 50.0% | 6.6 | -50.0% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +1.146% | +1.151 | 1355 | 1204 |
| MinkLoc | spectral-2k | -8.860% | +0.440 | 715 | 1882 |
| radialCNN | spectral-2k | -10.006% | -0.712 | 493 | 1811 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
