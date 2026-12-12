# Prediction analysis: spectral_UP_10000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 81.362%; macro precision: 70.543%; macro recall: 59.122%; macro F1: 62.033%.
- Mean predicted-class confidence: 0.850; correct: 0.904; incorrect: 0.615.
- 10-bin expected calibration error: 0.0371. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.69; median: 1.0; rank ≤1: 81.4%, rank ≤3: 94.4%, rank ≤5: 96.9%, rank ≤10: 98.7%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| UMQ-like | 24 | 0.000 | 0.000 | 24.46 | 0.658 |
| FUC | 15 | 0.000 | 0.000 | 3.53 | 0.639 |
| DTP-like | 5 | 0.000 | 0.000 | 13.00 | 0.775 |
| PEV | 5 | 0.000 | 0.000 | 8.80 | 0.546 |
| HG-like | 4 | 0.000 | 0.000 | 3.50 | 0.483 |
| KC2-like | 3 | 0.000 | 0.000 | 2.67 | 0.740 |
| FRU-like | 26 | 0.038 | 1.000 | 4.50 | 0.655 |
| DMF-like | 18 | 0.056 | 1.000 | 4.67 | 0.595 |
| D12-like | 15 | 0.067 | 0.091 | 4.80 | 0.438 |
| PEF | 7 | 0.143 | 0.500 | 6.14 | 0.576 |
| AJP | 12 | 0.167 | 0.182 | 3.92 | 0.661 |
| PLM-like | 27 | 0.185 | 0.185 | 3.59 | 0.535 |
| POV-like | 56 | 0.214 | 0.226 | 9.68 | 0.596 |
| PX4-like | 50 | 0.220 | 0.786 | 8.82 | 0.549 |
| PGV-like | 47 | 0.255 | 0.462 | 6.32 | 0.562 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| SPO-like | 30 | 1.000 | 0.938 | 1.00 | 0.861 |
| 2MR-like | 21 | 1.000 | 1.000 | 1.00 | 0.971 |
| TPP-like | 12 | 1.000 | 1.000 | 1.00 | 0.887 |
| PCG-like | 8 | 1.000 | 0.889 | 1.00 | 0.953 |
| ALY-like | 5 | 1.000 | 1.000 | 1.00 | 0.972 |
| CLA-like | 807 | 0.988 | 0.846 | 1.01 | 0.942 |
| NAG | 4431 | 0.987 | 0.958 | 1.03 | 0.958 |
| CDL | 206 | 0.985 | 0.879 | 1.09 | 0.956 |
| NAD-like | 43 | 0.977 | 0.913 | 1.02 | 0.989 |
| FMN-like | 37 | 0.973 | 1.000 | 1.03 | 0.980 |
| SF4-like | 255 | 0.973 | 0.988 | 1.15 | 0.962 |
| FES-like | 70 | 0.971 | 0.800 | 1.07 | 0.969 |
| 6EU | 24 | 0.958 | 1.000 | 1.08 | 0.960 |
| EHZ | 19 | 0.947 | 0.900 | 1.11 | 0.913 |
| GTP-like | 240 | 0.946 | 0.908 | 1.11 | 0.967 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 50 | 82 | 132 | 5.7% |
| NAG ↔ rare | 24 | 93 | 117 | 5.0% |
| BMA-like ↔ MAN-like | 57 | 56 | 113 | 4.9% |
| CA-like ↔ MG-like | 81 | 14 | 95 | 4.1% |
| AGS ↔ ATP-like | 61 | 32 | 93 | 4.0% |
| CA-like ↔ ZN-like | 26 | 61 | 87 | 3.8% |
| UNL ↔ rare | 58 | 12 | 70 | 3.0% |
| CYC-like ↔ rare | 66 | 3 | 69 | 3.0% |
| BCL ↔ CLA-like | 54 | 3 | 57 | 2.5% |
| CHL ↔ CLA-like | 50 | 5 | 55 | 2.4% |
| PEE-like ↔ rare | 18 | 33 | 51 | 2.2% |
| ADP-like ↔ ATP-like | 20 | 27 | 47 | 2.0% |
| PCW-like ↔ rare | 16 | 29 | 45 | 1.9% |
| MAN-like ↔ NAG | 18 | 18 | 36 | 1.6% |
| BCL ↔ rare | 4 | 31 | 35 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7QRM_J_204_UMQ | UMQ-like | LMT | 0.997 | 3 |
| 7QSK_Y_806_PC1 | PCW-like | PEE-like | 0.996 | 2 |
| 7XZH_B_904_POV | POV-like | PEE-like | 0.994 | 6 |
| 7EQD_K_101_07D | rare | BCL | 0.992 | 3 |
| 7EQD_W_101_07D | rare | BCL | 0.992 | 18 |
| 7Y4L_HE_1001_CYC | CYC-like | rare | 0.992 | 2 |
| 7XZH_A_902_POV | POV-like | PEE-like | 0.992 | 4 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 0.992 | 2 |
| 7EQD_Y_101_07D | rare | BCL | 0.991 | 2 |
| 7EQD_I_101_07D | rare | BCL | 0.991 | 3 |
| 7Y4L_H6_1001_CYC | CYC-like | rare | 0.990 | 2 |
| 7QRM_B_303_UMQ | UMQ-like | LMT | 0.990 | 3 |
| 7Y4L_BE_1001_CYC | CYC-like | rare | 0.990 | 2 |
| 7Y4L_DB_1001_CYC | CYC-like | rare | 0.990 | 2 |
| 7Y4L_D6_1001_CYC | CYC-like | rare | 0.989 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
