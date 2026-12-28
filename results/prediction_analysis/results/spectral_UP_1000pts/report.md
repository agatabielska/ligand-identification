# Prediction analysis: spectral_UP_1000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 78.784%; macro precision: 63.717%; macro recall: 57.030%; macro F1: 57.744%.
- Mean predicted-class confidence: 0.828; correct: 0.895; incorrect: 0.575.
- 10-bin expected calibration error: 0.0397. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.66; median: 1.0; rank ≤1: 78.8%, rank ≤3: 93.5%, rank ≤5: 96.7%, rank ≤10: 98.9%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 4.31 | 0.581 |
| UMQ-like | 24 | 0.000 | 0.000 | 19.58 | 0.706 |
| PEF | 7 | 0.000 | 0.000 | 8.43 | 0.576 |
| DTP-like | 5 | 0.000 | 0.000 | 5.00 | 0.711 |
| PEV | 5 | 0.000 | 0.000 | 13.80 | 0.473 |
| HG-like | 4 | 0.000 | 0.000 | 2.25 | 0.408 |
| DMF-like | 18 | 0.056 | 1.000 | 7.22 | 0.567 |
| D12-like | 15 | 0.067 | 0.050 | 4.00 | 0.505 |
| SEP-like | 18 | 0.111 | 0.667 | 2.78 | 0.565 |
| FUC | 15 | 0.133 | 0.667 | 3.93 | 0.697 |
| PGV-like | 47 | 0.149 | 0.175 | 5.26 | 0.501 |
| AJP | 12 | 0.167 | 0.333 | 4.00 | 0.515 |
| PLM-like | 27 | 0.185 | 0.208 | 3.37 | 0.317 |
| CHL | 86 | 0.186 | 0.696 | 1.90 | 0.775 |
| PX4-like | 50 | 0.220 | 0.917 | 11.04 | 0.532 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAD-like | 43 | 1.000 | 0.827 | 1.00 | 0.964 |
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.957 |
| EHZ | 19 | 1.000 | 0.826 | 1.00 | 0.925 |
| HEA | 14 | 1.000 | 0.875 | 1.00 | 0.940 |
| TPP-like | 12 | 1.000 | 0.923 | 1.00 | 0.974 |
| PCG-like | 8 | 1.000 | 0.667 | 1.00 | 0.936 |
| ALY-like | 5 | 1.000 | 1.000 | 1.00 | 0.774 |
| CLA-like | 807 | 0.983 | 0.793 | 1.02 | 0.932 |
| NAG | 4431 | 0.981 | 0.948 | 1.04 | 0.969 |
| FMN-like | 37 | 0.973 | 0.947 | 1.11 | 0.992 |
| SPO-like | 30 | 0.967 | 0.879 | 1.07 | 0.932 |
| SF4-like | 255 | 0.965 | 0.961 | 1.18 | 0.980 |
| FES-like | 70 | 0.957 | 0.761 | 1.16 | 0.932 |
| CDL | 206 | 0.956 | 0.895 | 1.35 | 0.978 |
| ADP-like | 359 | 0.928 | 0.847 | 1.13 | 0.952 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 38 | 97 | 135 | 5.1% |
| NAG ↔ rare | 20 | 102 | 122 | 4.6% |
| BMA-like ↔ MAN-like | 66 | 54 | 120 | 4.5% |
| CA-like ↔ MG-like | 85 | 24 | 109 | 4.1% |
| CA-like ↔ ZN-like | 35 | 68 | 103 | 3.9% |
| AGS ↔ ATP-like | 61 | 37 | 98 | 3.7% |
| BCL ↔ CLA-like | 90 | 5 | 95 | 3.6% |
| CYC-like ↔ rare | 72 | 6 | 78 | 3.0% |
| CHL ↔ CLA-like | 67 | 6 | 73 | 2.8% |
| MAN-like ↔ NAG | 24 | 35 | 59 | 2.2% |
| PEE-like ↔ rare | 14 | 38 | 52 | 2.0% |
| ATP-like ↔ rare | 5 | 42 | 47 | 1.8% |
| PCW-like ↔ PEE-like | 37 | 10 | 47 | 1.8% |
| BMA-like ↔ NAG | 23 | 20 | 43 | 1.6% |
| BCL ↔ rare | 4 | 35 | 39 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7QRM_J_204_UMQ | UMQ-like | LMT | 1.000 | 2 |
| 7Y4L_BE_1001_CYC | CYC-like | rare | 1.000 | 3 |
| 7EQD_F_101_07D | rare | BCL | 1.000 | 4 |
| 7Y4L_N6_1001_CYC | CYC-like | rare | 1.000 | 2 |
| 7EQD_D_101_07D | rare | BCL | 1.000 | 3 |
| 7QRM_P_102_UMQ | UMQ-like | LMT | 1.000 | 2 |
| 7EQD_I_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_3_101_07D | rare | BCL | 1.000 | 4 |
| 7EQD_A_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_Q_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_1_101_07D | rare | BCL | 0.999 | 3 |
| 7Y4L_MB_1001_CYC | CYC-like | rare | 0.999 | 4 |
| 7EQD_S_101_07D | rare | BCL | 0.999 | 4 |
| 7Y4L_I2_201_CYC | CYC-like | rare | 0.999 | 2 |
| 7EQD_O_101_07D | rare | BCL | 0.999 | 4 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
