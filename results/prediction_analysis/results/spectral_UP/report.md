# Prediction analysis: spectral_UP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 80.623%; macro precision: 66.436%; macro recall: 56.589%; macro F1: 59.607%.
- Mean predicted-class confidence: 0.836; correct: 0.893; incorrect: 0.599.
- 10-bin expected calibration error: 0.0300. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.75; median: 1.0; rank ≤1: 80.6%, rank ≤3: 94.1%, rank ≤5: 96.7%, rank ≤10: 98.6%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 5.12 | 0.640 |
| UMQ-like | 24 | 0.000 | 0.000 | 17.92 | 0.663 |
| DMF-like | 18 | 0.000 | 0.000 | 5.39 | 0.569 |
| PEF | 7 | 0.000 | 0.000 | 10.86 | 0.495 |
| DTP-like | 5 | 0.000 | 0.000 | 5.60 | 0.721 |
| PEV | 5 | 0.000 | 0.000 | 8.00 | 0.413 |
| HG-like | 4 | 0.000 | 0.000 | 3.00 | 0.430 |
| KC2-like | 3 | 0.000 | 0.000 | 2.33 | 0.804 |
| D12-like | 15 | 0.067 | 0.125 | 4.80 | 0.534 |
| FUC | 15 | 0.067 | 0.200 | 4.33 | 0.670 |
| PLM-like | 27 | 0.111 | 0.150 | 3.70 | 0.454 |
| SO4-like | 19 | 0.158 | 0.273 | 2.37 | 0.446 |
| AJP | 12 | 0.167 | 0.333 | 4.17 | 0.679 |
| PX4-like | 50 | 0.220 | 0.846 | 12.92 | 0.640 |
| POV-like | 56 | 0.232 | 0.213 | 8.66 | 0.567 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 1.000 | 1.00 | 0.970 |
| PCG-like | 8 | 1.000 | 1.000 | 1.00 | 0.971 |
| CLA-like | 807 | 0.989 | 0.830 | 1.01 | 0.934 |
| NAG | 4431 | 0.984 | 0.951 | 1.03 | 0.951 |
| NAD-like | 43 | 0.977 | 0.778 | 1.05 | 0.956 |
| FMN-like | 37 | 0.973 | 0.973 | 1.05 | 0.954 |
| FES-like | 70 | 0.971 | 0.810 | 1.07 | 0.948 |
| CDL | 206 | 0.971 | 0.877 | 1.14 | 0.970 |
| SF4-like | 255 | 0.969 | 0.980 | 1.21 | 0.954 |
| SPO-like | 30 | 0.967 | 0.935 | 1.03 | 0.847 |
| 6EU | 24 | 0.958 | 1.000 | 1.46 | 0.980 |
| EHZ | 19 | 0.947 | 0.900 | 1.05 | 0.899 |
| GTP-like | 240 | 0.933 | 0.896 | 1.22 | 0.964 |
| HEA | 14 | 0.929 | 0.867 | 1.07 | 0.886 |
| ADP-like | 359 | 0.928 | 0.843 | 1.25 | 0.950 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 56 | 92 | 148 | 6.1% |
| NAG ↔ rare | 23 | 106 | 129 | 5.3% |
| BMA-like ↔ MAN-like | 54 | 47 | 101 | 4.2% |
| CA-like ↔ MG-like | 80 | 12 | 92 | 3.8% |
| AGS ↔ ATP-like | 60 | 31 | 91 | 3.8% |
| CA-like ↔ ZN-like | 34 | 53 | 87 | 3.6% |
| CYC-like ↔ rare | 68 | 5 | 73 | 3.0% |
| BCL ↔ CLA-like | 65 | 2 | 67 | 2.8% |
| CHL ↔ CLA-like | 52 | 4 | 56 | 2.3% |
| MAN-like ↔ NAG | 23 | 30 | 53 | 2.2% |
| UNL ↔ rare | 45 | 7 | 52 | 2.2% |
| ADP-like ↔ ATP-like | 18 | 29 | 47 | 1.9% |
| PEE-like ↔ rare | 16 | 29 | 45 | 1.9% |
| PCW-like ↔ rare | 11 | 27 | 38 | 1.6% |
| CLA-like ↔ rare | 3 | 34 | 37 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7XZH_E_902_POV | POV-like | PEE-like | 0.997 | 6 |
| 7QRM_J_204_UMQ | UMQ-like | LMT | 0.997 | 2 |
| 7QRM_I_2005_UMQ | UMQ-like | LMT | 0.997 | 2 |
| 7Y4L_DB_1001_CYC | CYC-like | rare | 0.996 | 2 |
| 7Y4L_HE_1001_CYC | CYC-like | rare | 0.995 | 2 |
| 7Y4L_HD_1001_CYC | CYC-like | rare | 0.994 | 2 |
| 7QSK_I_201_PC1 | PCW-like | PEE-like | 0.993 | 2 |
| 8SEV_A_5101_AGS | AGS | ATP-like | 0.993 | 2 |
| 7EQD_M_404_07D | rare | BCL | 0.993 | 69 |
| 7EQD_5_202_07D | rare | BCL | 0.993 | 68 |
| 7Y4L_GE_201_CYC | CYC-like | rare | 0.993 | 2 |
| 7EQD_Y_101_07D | rare | BCL | 0.993 | 19 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 0.992 | 2 |
| 7EQD_A_101_07D | rare | BCL | 0.992 | 61 |
| 7EQD_O_101_07D | rare | BCL | 0.992 | 67 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
