# Prediction analysis: spectral_TU.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 73.450%; macro precision: 56.209%; macro recall: 46.255%; macro F1: 47.834%.
- Mean predicted-class confidence: 0.750; correct: 0.831; incorrect: 0.524.
- 10-bin expected calibration error: 0.0158. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.93; median: 1.0; rank ≤1: 73.4%, rank ≤3: 90.7%, rank ≤5: 95.0%, rank ≤10: 98.0%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 8.62 | 0.637 |
| UMQ-like | 24 | 0.000 | 0.000 | 19.04 | 0.513 |
| DMF-like | 18 | 0.000 | 0.000 | 7.50 | 0.427 |
| SEP-like | 18 | 0.000 | 0.000 | 4.44 | 0.638 |
| D12-like | 15 | 0.000 | 0.000 | 7.13 | 0.325 |
| FUC | 15 | 0.000 | 0.000 | 5.73 | 0.697 |
| PEF | 7 | 0.000 | 0.000 | 15.00 | 0.287 |
| DTP-like | 5 | 0.000 | 0.000 | 5.00 | 0.768 |
| PEV | 5 | 0.000 | 0.000 | 11.80 | 0.329 |
| HG-like | 4 | 0.000 | 0.000 | 5.00 | 0.373 |
| KC2-like | 3 | 0.000 | 0.000 | 4.33 | 0.729 |
| CHL | 86 | 0.023 | 0.400 | 2.15 | 0.819 |
| PGV-like | 47 | 0.043 | 0.080 | 5.19 | 0.430 |
| LMG | 17 | 0.059 | 0.500 | 7.06 | 0.388 |
| PLM-like | 27 | 0.074 | 0.095 | 6.11 | 0.317 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| PCG-like | 8 | 1.000 | 0.727 | 1.00 | 0.791 |
| ALY-like | 5 | 1.000 | 0.714 | 1.00 | 0.813 |
| CLA-like | 807 | 0.991 | 0.758 | 1.01 | 0.908 |
| NAG | 4431 | 0.977 | 0.856 | 1.05 | 0.883 |
| SF4-like | 255 | 0.961 | 0.939 | 1.22 | 0.961 |
| 2MR-like | 21 | 0.952 | 1.000 | 1.05 | 0.908 |
| EHZ | 19 | 0.947 | 0.947 | 1.16 | 0.894 |
| FMN-like | 37 | 0.946 | 0.714 | 1.16 | 0.973 |
| NAD-like | 43 | 0.930 | 0.667 | 1.26 | 0.959 |
| AMP-like | 27 | 0.926 | 0.833 | 1.22 | 0.950 |
| CDL | 206 | 0.917 | 0.811 | 1.28 | 0.902 |
| 6EU | 24 | 0.917 | 1.000 | 1.79 | 0.990 |
| GTP-like | 240 | 0.904 | 0.893 | 1.59 | 0.952 |
| ADP-like | 359 | 0.894 | 0.787 | 1.21 | 0.904 |
| FES-like | 70 | 0.886 | 0.747 | 1.34 | 0.882 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 25 | 209 | 234 | 7.1% |
| MAN-like ↔ NAG | 194 | 35 | 229 | 6.9% |
| BMA-like ↔ NAG | 145 | 11 | 156 | 4.7% |
| MG-like ↔ ZN-like | 49 | 82 | 131 | 4.0% |
| CA-like ↔ ZN-like | 54 | 70 | 124 | 3.8% |
| BCL ↔ CLA-like | 101 | 3 | 104 | 3.1% |
| CA-like ↔ MG-like | 61 | 23 | 84 | 2.5% |
| CHL ↔ CLA-like | 81 | 0 | 81 | 2.5% |
| AGS ↔ ATP-like | 57 | 21 | 78 | 2.4% |
| PEE-like ↔ rare | 37 | 38 | 75 | 2.3% |
| CLR ↔ Y01 | 39 | 28 | 67 | 2.0% |
| PCW-like ↔ rare | 30 | 36 | 66 | 2.0% |
| CYC-like ↔ rare | 63 | 0 | 63 | 1.9% |
| LMT ↔ rare | 42 | 9 | 51 | 1.5% |
| ADP-like ↔ ATP-like | 23 | 27 | 50 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_M_404_07D | rare | BCL | 0.996 | 3 |
| 7EQD_I_101_07D | rare | BCL | 0.996 | 3 |
| 7EQD_D_101_07D | rare | BCL | 0.995 | 3 |
| 7EQD_O_101_07D | rare | BCL | 0.994 | 3 |
| 7EQD_F_101_07D | rare | BCL | 0.994 | 3 |
| 7EQD_S_101_07D | rare | BCL | 0.994 | 3 |
| 8GWA_2_406_BCL | BCL | CLA-like | 0.991 | 3 |
| 8SNB_PL_501_GTP | GTP-like | GDP-like | 0.991 | 2 |
| 7EQD_9_101_07D | rare | BCL | 0.988 | 3 |
| 6PDT_D_601_GLC | rare | NAG | 0.988 | 3 |
| 7EQD_Y_101_07D | rare | BCL | 0.986 | 3 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 0.985 | 2 |
| 7Y4L_MB_1001_CYC | CYC-like | rare | 0.985 | 2 |
| 7EQD_Q_101_07D | rare | BCL | 0.985 | 3 |
| 8GWA_2_407_BCL | BCL | CLA-like | 0.984 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
