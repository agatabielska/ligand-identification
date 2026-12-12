# Prediction analysis: radialCNN_TP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 64.524%; macro precision: 38.657%; macro recall: 29.795%; macro F1: 30.690%.
- Mean predicted-class confidence: 0.650; correct: 0.736; incorrect: 0.495.
- 10-bin expected calibration error: 0.0141. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 2.42; median: 1.0; rank ≤1: 64.5%, rank ≤3: 85.3%, rank ≤5: 92.2%, rank ≤10: 96.7%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| BMA-like | 201 | 0.000 | 0.000 | 3.41 | 0.674 |
| FME | 75 | 0.000 | 0.000 | 5.08 | 0.722 |
| FRU-like | 26 | 0.000 | 0.000 | 10.15 | 0.689 |
| 9TY | 24 | 0.000 | 0.000 | 5.21 | 0.709 |
| UMQ-like | 24 | 0.000 | 0.000 | 35.38 | 0.351 |
| PLC | 19 | 0.000 | 0.000 | 14.68 | 0.304 |
| SO4-like | 19 | 0.000 | 0.000 | 6.68 | 0.434 |
| DMF-like | 18 | 0.000 | 0.000 | 13.78 | 0.463 |
| SEP-like | 18 | 0.000 | 0.000 | 7.28 | 0.692 |
| 9Z9 | 15 | 0.000 | 0.000 | 9.67 | 0.521 |
| D12-like | 15 | 0.000 | 0.000 | 9.40 | 0.338 |
| FUC | 15 | 0.000 | 0.000 | 7.00 | 0.568 |
| AJP | 12 | 0.000 | 0.000 | 11.50 | 0.413 |
| DGD | 8 | 0.000 | 0.000 | 10.88 | 0.334 |
| PEF | 7 | 0.000 | 0.000 | 20.86 | 0.316 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAG | 4431 | 0.964 | 0.802 | 1.12 | 0.817 |
| CLA-like | 807 | 0.944 | 0.647 | 1.11 | 0.769 |
| SF4-like | 255 | 0.910 | 0.781 | 1.43 | 0.934 |
| 2MR-like | 21 | 0.905 | 0.826 | 1.48 | 0.735 |
| EHZ | 19 | 0.895 | 0.895 | 1.47 | 0.832 |
| FMN-like | 37 | 0.865 | 0.711 | 2.05 | 0.864 |
| AMP-like | 27 | 0.852 | 0.793 | 2.74 | 0.749 |
| GTP-like | 240 | 0.842 | 0.701 | 1.85 | 0.912 |
| MG-like | 412 | 0.786 | 0.454 | 1.45 | 0.455 |
| CDL | 206 | 0.777 | 0.648 | 1.77 | 0.670 |
| ATP-like | 411 | 0.708 | 0.619 | 1.85 | 0.651 |
| 6EU | 24 | 0.667 | 0.762 | 2.92 | 0.812 |
| CYC-like | 245 | 0.665 | 0.787 | 1.76 | 0.674 |
| GDP-like | 148 | 0.655 | 0.882 | 2.97 | 0.732 |
| CMP-like | 8 | 0.625 | 0.714 | 2.25 | 0.556 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 61 | 292 | 353 | 8.0% |
| MAN-like ↔ NAG | 252 | 10 | 262 | 5.9% |
| BMA-like ↔ NAG | 186 | 1 | 187 | 4.2% |
| MG-like ↔ ZN-like | 19 | 164 | 183 | 4.1% |
| CA-like ↔ MG-like | 112 | 23 | 135 | 3.1% |
| BCL ↔ CLA-like | 115 | 12 | 127 | 2.9% |
| PEE-like ↔ rare | 61 | 66 | 127 | 2.9% |
| CLA-like ↔ rare | 10 | 98 | 108 | 2.4% |
| ATP-like ↔ rare | 48 | 33 | 81 | 1.8% |
| CLR ↔ Y01 | 72 | 9 | 81 | 1.8% |
| ADP-like ↔ ATP-like | 46 | 33 | 79 | 1.8% |
| CHL ↔ CLA-like | 78 | 1 | 79 | 1.8% |
| FME ↔ NAG | 74 | 1 | 75 | 1.7% |
| CYC-like ↔ rare | 55 | 15 | 70 | 1.6% |
| ADP-like ↔ rare | 43 | 22 | 65 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 6S6S_D_1502_F3S | F3S | SF4-like | 0.997 | 2 |
| 8ABB_P_301_FES | FES-like | SF4-like | 0.977 | 3 |
| 6PDT_D_601_GLC | rare | NAG | 0.976 | 2 |
| 6DNF_B_401_CA | CA-like | SF4-like | 0.976 | 14 |
| 6PLT_D_504_UNL | UNL | NAG | 0.976 | 6 |
| 7QSK_L_1_FME | FME | NAG | 0.973 | 6 |
| 6UWZ_K_7_MAN | MAN-like | NAG | 0.972 | 4 |
| 6PLT_D_511_UNL | UNL | NAG | 0.972 | 7 |
| 6PLT_E_504_UNL | UNL | NAG | 0.971 | 6 |
| 8DD3_G_3_BMA | BMA-like | NAG | 0.971 | 2 |
| 7TU9_D_502_SY9 | rare | NAG | 0.970 | 3 |
| 7R41_L_1_FME | FME | NAG | 0.969 | 3 |
| 6ON2_B_801_ATP | ATP-like | GTP-like | 0.969 | 3 |
| 8AA0_C_2_FRU | FRU-like | NAG | 0.968 | 10 |
| 7QSM_K_1_FME | FME | NAG | 0.968 | 3 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
