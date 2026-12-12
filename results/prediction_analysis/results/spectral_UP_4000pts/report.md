# Prediction analysis: spectral_UP_4000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 81.065%; macro precision: 70.224%; macro recall: 59.316%; macro F1: 62.107%.
- Mean predicted-class confidence: 0.839; correct: 0.897; incorrect: 0.595.
- 10-bin expected calibration error: 0.0287. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.68; median: 1.0; rank ≤1: 81.1%, rank ≤3: 94.4%, rank ≤5: 96.8%, rank ≤10: 98.7%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| UMQ-like | 24 | 0.000 | 0.000 | 17.71 | 0.623 |
| DMF-like | 18 | 0.000 | 0.000 | 4.89 | 0.547 |
| PEF | 7 | 0.000 | 0.000 | 10.14 | 0.424 |
| DTP-like | 5 | 0.000 | 0.000 | 3.80 | 0.794 |
| PEV | 5 | 0.000 | 0.000 | 7.40 | 0.519 |
| HG-like | 4 | 0.000 | 0.000 | 3.00 | 0.491 |
| FRU-like | 26 | 0.038 | 1.000 | 4.96 | 0.683 |
| D12-like | 15 | 0.067 | 0.077 | 5.00 | 0.481 |
| FUC | 15 | 0.067 | 0.250 | 4.40 | 0.634 |
| AJP | 12 | 0.083 | 0.333 | 4.25 | 0.672 |
| POV-like | 56 | 0.214 | 0.200 | 10.23 | 0.554 |
| PX4-like | 50 | 0.220 | 0.846 | 10.68 | 0.642 |
| SEP-like | 18 | 0.222 | 0.667 | 2.28 | 0.755 |
| PGV-like | 47 | 0.255 | 0.414 | 5.28 | 0.546 |
| PLM-like | 27 | 0.259 | 0.233 | 2.78 | 0.443 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.968 |
| TPP-like | 12 | 1.000 | 1.000 | 1.00 | 0.936 |
| CMP-like | 8 | 1.000 | 0.889 | 1.00 | 0.755 |
| PCG-like | 8 | 1.000 | 0.889 | 1.00 | 0.979 |
| ALY-like | 5 | 1.000 | 0.833 | 1.00 | 0.849 |
| CLA-like | 807 | 0.989 | 0.843 | 1.01 | 0.943 |
| FES-like | 70 | 0.986 | 0.793 | 1.06 | 0.964 |
| NAG | 4431 | 0.984 | 0.952 | 1.03 | 0.957 |
| CDL | 206 | 0.976 | 0.874 | 1.11 | 0.965 |
| SF4-like | 255 | 0.961 | 0.968 | 1.17 | 0.962 |
| 6EU | 24 | 0.958 | 1.000 | 1.17 | 0.983 |
| NAD-like | 43 | 0.953 | 0.911 | 1.05 | 0.949 |
| GTP-like | 240 | 0.950 | 0.905 | 1.12 | 0.970 |
| EHZ | 19 | 0.947 | 0.900 | 1.05 | 0.836 |
| FMN-like | 37 | 0.946 | 1.000 | 1.05 | 0.980 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 29 | 104 | 133 | 5.6% |
| MG-like ↔ ZN-like | 40 | 87 | 127 | 5.4% |
| BMA-like ↔ MAN-like | 50 | 54 | 104 | 4.4% |
| CA-like ↔ MG-like | 80 | 20 | 100 | 4.2% |
| AGS ↔ ATP-like | 66 | 28 | 94 | 4.0% |
| CA-like ↔ ZN-like | 25 | 62 | 87 | 3.7% |
| CYC-like ↔ rare | 74 | 6 | 80 | 3.4% |
| UNL ↔ rare | 61 | 12 | 73 | 3.1% |
| CHL ↔ CLA-like | 55 | 3 | 58 | 2.5% |
| BCL ↔ CLA-like | 50 | 2 | 52 | 2.2% |
| ADP-like ↔ ATP-like | 21 | 30 | 51 | 2.2% |
| MAN-like ↔ NAG | 25 | 22 | 47 | 2.0% |
| PCW-like ↔ PEE-like | 30 | 14 | 44 | 1.9% |
| PEE-like ↔ rare | 19 | 24 | 43 | 1.8% |
| BMA-like ↔ NAG | 28 | 13 | 41 | 1.7% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 8SEV_B_5101_AGS | AGS | ATP-like | 0.998 | 3 |
| 6ZWO_B_2601_AGS | AGS | ATP-like | 0.995 | 2 |
| 7QRM_J_204_UMQ | UMQ-like | LMT | 0.995 | 3 |
| 7VD9_B_1202_NDP | NAP-like | rare | 0.993 | 33 |
| 7QRM_B_303_UMQ | UMQ-like | LMT | 0.992 | 3 |
| 8SEV_A_5101_AGS | AGS | ATP-like | 0.992 | 4 |
| 7FDI_E_601_NAG | NAG | rare | 0.992 | 2 |
| 7VD9_C_602_NDP | NAP-like | rare | 0.992 | 34 |
| 6ZWM_B_2601_AGS | AGS | ATP-like | 0.991 | 3 |
| 7EQD_M_403_07D | rare | BCL | 0.991 | 8 |
| 7F0L_Q_102_LMT | LMT | rare | 0.991 | 2 |
| 7Y4L_E6_1001_CYC | CYC-like | rare | 0.991 | 2 |
| 7EQD_9_101_07D | rare | BCL | 0.991 | 47 |
| 7Y4L_GD_201_CYC | CYC-like | rare | 0.990 | 2 |
| 7VD9_A_602_NDP | NAP-like | rare | 0.990 | 31 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
