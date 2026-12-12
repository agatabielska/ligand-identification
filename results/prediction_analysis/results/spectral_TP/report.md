# Prediction analysis: spectral_TP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 72.767%; macro precision: 54.818%; macro recall: 45.567%; macro F1: 47.289%.
- Mean predicted-class confidence: 0.746; correct: 0.827; incorrect: 0.531.
- 10-bin expected calibration error: 0.0190. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 2.07; median: 1.0; rank ≤1: 72.8%, rank ≤3: 89.9%, rank ≤5: 94.3%, rank ≤10: 97.6%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 8.58 | 0.646 |
| UMQ-like | 24 | 0.000 | 0.000 | 22.58 | 0.460 |
| DMF-like | 18 | 0.000 | 0.000 | 8.17 | 0.425 |
| SEP-like | 18 | 0.000 | 0.000 | 4.78 | 0.677 |
| D12-like | 15 | 0.000 | 0.000 | 7.27 | 0.344 |
| FUC | 15 | 0.000 | 0.000 | 6.33 | 0.642 |
| AJP | 12 | 0.000 | 0.000 | 6.33 | 0.542 |
| PEF | 7 | 0.000 | 0.000 | 17.14 | 0.353 |
| DTP-like | 5 | 0.000 | 0.000 | 3.40 | 0.814 |
| PEV | 5 | 0.000 | 0.000 | 13.40 | 0.370 |
| HG-like | 4 | 0.000 | 0.000 | 7.00 | 0.490 |
| KC2-like | 3 | 0.000 | 0.000 | 4.33 | 0.718 |
| CHL | 86 | 0.023 | 0.500 | 2.27 | 0.817 |
| SO4-like | 19 | 0.053 | 0.500 | 5.16 | 0.428 |
| BMA-like | 201 | 0.070 | 0.359 | 2.80 | 0.661 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 0.913 | 1.00 | 0.901 |
| PCG-like | 8 | 1.000 | 0.667 | 1.00 | 0.826 |
| CLA-like | 807 | 0.986 | 0.758 | 1.02 | 0.898 |
| NAG | 4431 | 0.972 | 0.850 | 1.06 | 0.872 |
| FMN-like | 37 | 0.946 | 0.778 | 1.14 | 0.966 |
| SF4-like | 255 | 0.945 | 0.953 | 1.25 | 0.959 |
| NAD-like | 43 | 0.930 | 0.816 | 1.09 | 0.946 |
| AMP-like | 27 | 0.926 | 0.893 | 1.15 | 0.937 |
| GTP-like | 240 | 0.925 | 0.860 | 1.68 | 0.946 |
| 6EU | 24 | 0.917 | 0.957 | 1.62 | 0.937 |
| FES-like | 70 | 0.914 | 0.681 | 1.29 | 0.868 |
| EHZ | 19 | 0.895 | 0.944 | 1.32 | 0.907 |
| CDL | 206 | 0.893 | 0.811 | 1.38 | 0.905 |
| ADP-like | 359 | 0.858 | 0.804 | 1.38 | 0.893 |
| MG-like | 412 | 0.837 | 0.607 | 1.28 | 0.651 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 42 | 217 | 259 | 7.6% |
| MAN-like ↔ NAG | 188 | 30 | 218 | 6.4% |
| BMA-like ↔ NAG | 158 | 11 | 169 | 5.0% |
| MG-like ↔ ZN-like | 36 | 94 | 130 | 3.8% |
| CA-like ↔ ZN-like | 44 | 64 | 108 | 3.2% |
| BCL ↔ CLA-like | 97 | 3 | 100 | 2.9% |
| CA-like ↔ MG-like | 72 | 25 | 97 | 2.9% |
| AGS ↔ ATP-like | 63 | 19 | 82 | 2.4% |
| CHL ↔ CLA-like | 81 | 0 | 81 | 2.4% |
| PEE-like ↔ rare | 41 | 39 | 80 | 2.4% |
| CLR ↔ Y01 | 42 | 26 | 68 | 2.0% |
| CYC-like ↔ rare | 62 | 5 | 67 | 2.0% |
| ADP-like ↔ ATP-like | 28 | 32 | 60 | 1.8% |
| CLR ↔ rare | 23 | 26 | 49 | 1.4% |
| PCW-like ↔ rare | 32 | 17 | 49 | 1.4% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_A_101_07D | rare | BCL | 0.999 | 3 |
| 7Y4L_CB_1001_CYC | CYC-like | rare | 0.998 | 2 |
| 7EQD_9_101_07D | rare | BCL | 0.998 | 2 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 0.998 | 2 |
| 7EQD_D_101_07D | rare | BCL | 0.996 | 3 |
| 7EQD_O_101_07D | rare | BCL | 0.996 | 3 |
| 7EQD_L_307_07D | rare | BCL | 0.994 | 3 |
| 7RU4_B_3_FUC | FUC | FES-like | 0.994 | 7 |
| 5O09_1A_501_GDP | GDP-like | GTP-like | 0.994 | 2 |
| 7EQD_K_101_07D | rare | BCL | 0.993 | 2 |
| 7EQD_S_101_07D | rare | BCL | 0.992 | 3 |
| 5O09_6A_501_GDP | GDP-like | GTP-like | 0.991 | 2 |
| 7Y4L_N6_1001_CYC | CYC-like | rare | 0.991 | 2 |
| 8SNB_PL_501_GTP | GTP-like | GDP-like | 0.990 | 2 |
| 7Y4L_73_1001_CYC | CYC-like | rare | 0.990 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
