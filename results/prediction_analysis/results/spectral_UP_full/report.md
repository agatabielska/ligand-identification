# Prediction analysis: spectral_UP_full.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 82.085%; macro precision: 67.183%; macro recall: 61.775%; macro F1: 62.238%.
- Mean predicted-class confidence: 0.859; correct: 0.915; incorrect: 0.604.
- 10-bin expected calibration error: 0.0380. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.56; median: 1.0; rank ≤1: 82.1%, rank ≤3: 94.9%, rank ≤5: 97.5%, rank ≤10: 99.1%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| UMQ-like | 24 | 0.000 | 0.000 | 18.54 | 0.747 |
| DMF-like | 18 | 0.000 | 0.000 | 3.83 | 0.573 |
| PEF | 7 | 0.000 | 0.000 | 6.14 | 0.732 |
| DTP-like | 5 | 0.000 | 0.000 | 4.40 | 0.737 |
| PEV | 5 | 0.000 | 0.000 | 12.40 | 0.434 |
| HG-like | 4 | 0.000 | 0.000 | 3.00 | 0.433 |
| AJP | 12 | 0.083 | 0.333 | 3.67 | 0.643 |
| D12-like | 15 | 0.133 | 0.100 | 3.93 | 0.585 |
| FRU-like | 26 | 0.154 | 1.000 | 3.46 | 0.581 |
| FUC | 15 | 0.200 | 0.375 | 3.27 | 0.666 |
| PGV-like | 47 | 0.213 | 0.217 | 7.38 | 0.570 |
| SEP-like | 18 | 0.222 | 0.571 | 2.11 | 0.537 |
| POV-like | 56 | 0.232 | 0.241 | 8.70 | 0.519 |
| ZN-like | 219 | 0.237 | 0.416 | 2.00 | 0.525 |
| PX4-like | 50 | 0.260 | 0.565 | 4.08 | 0.521 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAD-like | 43 | 1.000 | 0.878 | 1.00 | 0.987 |
| B3U-like | 26 | 1.000 | 0.839 | 1.00 | 0.950 |
| 2MR-like | 21 | 1.000 | 0.913 | 1.00 | 0.987 |
| EHZ | 19 | 1.000 | 0.826 | 1.00 | 0.967 |
| HEA | 14 | 1.000 | 0.875 | 1.00 | 0.961 |
| TPP-like | 12 | 1.000 | 0.923 | 1.00 | 0.972 |
| PQN | 11 | 1.000 | 0.917 | 1.00 | 0.880 |
| DGD | 8 | 1.000 | 0.667 | 1.00 | 0.831 |
| ALY-like | 5 | 1.000 | 0.455 | 1.00 | 0.956 |
| CLA-like | 807 | 0.990 | 0.835 | 1.01 | 0.947 |
| NAG | 4431 | 0.989 | 0.971 | 1.02 | 0.978 |
| CDL | 206 | 0.981 | 0.894 | 1.17 | 0.986 |
| FMN-like | 37 | 0.973 | 0.900 | 1.03 | 0.987 |
| FES-like | 70 | 0.971 | 0.773 | 1.09 | 0.972 |
| SF4-like | 255 | 0.969 | 0.972 | 1.08 | 0.988 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 45 | 114 | 159 | 7.1% |
| BMA-like ↔ MAN-like | 49 | 64 | 113 | 5.1% |
| CA-like ↔ MG-like | 87 | 11 | 98 | 4.4% |
| AGS ↔ ATP-like | 53 | 28 | 81 | 3.6% |
| NAG ↔ rare | 14 | 66 | 80 | 3.6% |
| CA-like ↔ ZN-like | 23 | 52 | 75 | 3.4% |
| BCL ↔ CLA-like | 69 | 3 | 72 | 3.2% |
| CYC-like ↔ rare | 66 | 2 | 68 | 3.0% |
| CHL ↔ CLA-like | 49 | 5 | 54 | 2.4% |
| ATP-like ↔ rare | 9 | 40 | 49 | 2.2% |
| UNL ↔ rare | 34 | 15 | 49 | 2.2% |
| ADP-like ↔ ATP-like | 11 | 30 | 41 | 1.8% |
| PCW-like ↔ rare | 17 | 24 | 41 | 1.8% |
| PCW-like ↔ PEE-like | 32 | 8 | 40 | 1.8% |
| MAN-like ↔ rare | 3 | 33 | 36 | 1.6% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_Q_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_O_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_1_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_5_202_07D | rare | BCL | 1.000 | 3 |
| 7EQD_A_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_D_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_S_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_7_101_07D | rare | BCL | 1.000 | 6 |
| 7EQD_M_403_07D | rare | BCL | 1.000 | 4 |
| 7EQD_K_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_3_101_07D | rare | BCL | 1.000 | 4 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 1.000 | 33 |
| 7EQD_U_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_W_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_F_101_07D | rare | BCL | 1.000 | 8 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
