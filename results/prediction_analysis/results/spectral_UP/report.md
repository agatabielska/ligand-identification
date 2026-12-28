# Prediction analysis: spectral_UP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 80.125%; macro precision: 64.180%; macro recall: 58.516%; macro F1: 59.508%.
- Mean predicted-class confidence: 0.846; correct: 0.906; incorrect: 0.601.
- 10-bin expected calibration error: 0.0444. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.58; median: 1.0; rank ≤1: 80.1%, rank ≤3: 94.3%, rank ≤5: 96.9%, rank ≤10: 99.0%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 4.31 | 0.678 |
| UMQ-like | 24 | 0.000 | 0.000 | 15.33 | 0.688 |
| PEF | 7 | 0.000 | 0.000 | 8.29 | 0.622 |
| DTP-like | 5 | 0.000 | 0.000 | 5.60 | 0.787 |
| PEV | 5 | 0.000 | 0.000 | 12.60 | 0.515 |
| HG-like | 4 | 0.000 | 0.000 | 2.75 | 0.462 |
| KC2-like | 3 | 0.000 | 0.000 | 2.67 | 0.733 |
| DMF-like | 18 | 0.056 | 0.500 | 5.00 | 0.553 |
| AJP | 12 | 0.083 | 0.125 | 4.08 | 0.616 |
| D12-like | 15 | 0.133 | 0.087 | 4.00 | 0.484 |
| FUC | 15 | 0.133 | 0.333 | 3.93 | 0.696 |
| PLM-like | 27 | 0.185 | 0.250 | 3.48 | 0.450 |
| PGV-like | 47 | 0.213 | 0.278 | 5.60 | 0.495 |
| PX4-like | 50 | 0.220 | 0.688 | 7.92 | 0.557 |
| POV-like | 56 | 0.232 | 0.224 | 7.14 | 0.538 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAD-like | 43 | 1.000 | 0.843 | 1.00 | 0.984 |
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.967 |
| HEA | 14 | 1.000 | 0.875 | 1.00 | 0.939 |
| TPP-like | 12 | 1.000 | 0.600 | 1.00 | 0.924 |
| PQN | 11 | 1.000 | 0.917 | 1.00 | 0.923 |
| CMP-like | 8 | 1.000 | 1.000 | 1.00 | 0.764 |
| PCG-like | 8 | 1.000 | 0.800 | 1.00 | 0.970 |
| NAG | 4431 | 0.985 | 0.953 | 1.03 | 0.975 |
| CLA-like | 807 | 0.981 | 0.822 | 1.02 | 0.935 |
| FMN-like | 37 | 0.973 | 0.900 | 1.05 | 0.982 |
| SF4-like | 255 | 0.973 | 0.965 | 1.24 | 0.978 |
| CDL | 206 | 0.966 | 0.913 | 1.24 | 0.990 |
| 6EU | 24 | 0.958 | 0.920 | 1.08 | 0.994 |
| FES-like | 70 | 0.957 | 0.798 | 1.11 | 0.938 |
| ADP-like | 359 | 0.933 | 0.852 | 1.13 | 0.958 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 29 | 90 | 119 | 4.8% |
| NAG ↔ rare | 16 | 96 | 112 | 4.5% |
| BMA-like ↔ MAN-like | 55 | 55 | 110 | 4.4% |
| CA-like ↔ MG-like | 71 | 36 | 107 | 4.3% |
| CA-like ↔ ZN-like | 31 | 75 | 106 | 4.3% |
| AGS ↔ ATP-like | 61 | 32 | 93 | 3.8% |
| BCL ↔ CLA-like | 78 | 4 | 82 | 3.3% |
| CYC-like ↔ rare | 72 | 5 | 77 | 3.1% |
| CHL ↔ CLA-like | 53 | 10 | 63 | 2.5% |
| PEE-like ↔ rare | 14 | 41 | 55 | 2.2% |
| MAN-like ↔ NAG | 18 | 34 | 52 | 2.1% |
| UNL ↔ rare | 35 | 17 | 52 | 2.1% |
| PCW-like ↔ rare | 14 | 30 | 44 | 1.8% |
| ADP-like ↔ ATP-like | 17 | 24 | 41 | 1.7% |
| PCW-like ↔ PEE-like | 29 | 11 | 40 | 1.6% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_Y_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_F_101_07D | rare | BCL | 1.000 | 4 |
| 7QRM_J_204_UMQ | UMQ-like | LMT | 1.000 | 3 |
| 7EQD_D_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_S_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_9_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_O_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_W_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_7_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_3_101_07D | rare | BCL | 1.000 | 4 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 1.000 | 2 |
| 7EQD_I_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_U_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_Q_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_1_101_07D | rare | BCL | 1.000 | 4 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
