# Prediction analysis: spectral_UP_4000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 80.495%; macro precision: 66.999%; macro recall: 60.209%; macro F1: 61.091%.
- Mean predicted-class confidence: 0.833; correct: 0.894; incorrect: 0.577.
- 10-bin expected calibration error: 0.0276. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.62; median: 1.0; rank ≤1: 80.5%, rank ≤3: 93.9%, rank ≤5: 96.9%, rank ≤10: 98.9%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| UMQ-like | 24 | 0.000 | 0.000 | 16.21 | 0.717 |
| DMF-like | 18 | 0.000 | 0.000 | 8.39 | 0.534 |
| DTP-like | 5 | 0.000 | 0.000 | 5.00 | 0.702 |
| PEV | 5 | 0.000 | 0.000 | 13.40 | 0.320 |
| KC2-like | 3 | 0.000 | 0.000 | 2.33 | 0.625 |
| FRU-like | 26 | 0.038 | 1.000 | 4.38 | 0.646 |
| AJP | 12 | 0.083 | 0.200 | 4.33 | 0.549 |
| D12-like | 15 | 0.133 | 0.095 | 3.93 | 0.458 |
| PEF | 7 | 0.143 | 0.500 | 6.43 | 0.619 |
| ZN-like | 219 | 0.164 | 0.330 | 2.18 | 0.516 |
| PGV-like | 47 | 0.170 | 0.216 | 5.77 | 0.479 |
| POV-like | 56 | 0.196 | 0.141 | 6.36 | 0.500 |
| FUC | 15 | 0.200 | 0.500 | 3.73 | 0.662 |
| PX4-like | 50 | 0.220 | 0.846 | 10.04 | 0.467 |
| SEP-like | 18 | 0.278 | 0.714 | 2.61 | 0.569 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.963 |
| LUT | 15 | 1.000 | 0.750 | 1.00 | 0.707 |
| HEA | 14 | 1.000 | 0.933 | 1.00 | 0.905 |
| TPP-like | 12 | 1.000 | 0.800 | 1.00 | 0.971 |
| PQN | 11 | 1.000 | 0.846 | 1.00 | 0.954 |
| PCG-like | 8 | 1.000 | 0.727 | 1.00 | 0.965 |
| ALY-like | 5 | 1.000 | 0.833 | 1.00 | 0.903 |
| CLA-like | 807 | 0.986 | 0.824 | 1.01 | 0.926 |
| NAG | 4431 | 0.984 | 0.957 | 1.03 | 0.963 |
| NAD-like | 43 | 0.977 | 0.894 | 1.05 | 0.967 |
| CDL | 206 | 0.976 | 0.905 | 1.21 | 0.981 |
| FMN-like | 37 | 0.973 | 0.923 | 1.03 | 0.992 |
| SF4-like | 255 | 0.973 | 0.965 | 1.16 | 0.976 |
| FES-like | 70 | 0.971 | 0.764 | 1.10 | 0.963 |
| 6EU | 24 | 0.958 | 1.000 | 1.50 | 0.968 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 42 | 101 | 143 | 5.9% |
| NAG ↔ rare | 24 | 84 | 108 | 4.4% |
| BMA-like ↔ MAN-like | 51 | 55 | 106 | 4.4% |
| CA-like ↔ ZN-like | 23 | 81 | 104 | 4.3% |
| CA-like ↔ MG-like | 82 | 14 | 96 | 4.0% |
| AGS ↔ ATP-like | 60 | 25 | 85 | 3.5% |
| CYC-like ↔ rare | 69 | 6 | 75 | 3.1% |
| BCL ↔ CLA-like | 71 | 3 | 74 | 3.0% |
| CHL ↔ CLA-like | 56 | 6 | 62 | 2.6% |
| UNL ↔ rare | 42 | 14 | 56 | 2.3% |
| MAN-like ↔ NAG | 21 | 28 | 49 | 2.0% |
| PEE-like ↔ rare | 15 | 30 | 45 | 1.9% |
| ADP-like ↔ ATP-like | 13 | 27 | 40 | 1.6% |
| PCW-like ↔ PEE-like | 31 | 7 | 38 | 1.6% |
| CLR ↔ rare | 15 | 21 | 36 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_F_101_07D | rare | BCL | 1.000 | 9 |
| 7EQD_I_101_07D | rare | BCL | 1.000 | 6 |
| 7EQD_D_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_S_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_Y_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_K_101_07D | rare | BCL | 1.000 | 3 |
| 7QRM_J_204_UMQ | UMQ-like | LMT | 1.000 | 3 |
| 7EQD_7_101_07D | rare | BCL | 0.999 | 6 |
| 7EQD_3_101_07D | rare | BCL | 0.999 | 6 |
| 7EQD_O_101_07D | rare | BCL | 0.999 | 5 |
| 7EQD_A_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_9_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_U_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_W_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_5_202_07D | rare | BCL | 0.999 | 7 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
