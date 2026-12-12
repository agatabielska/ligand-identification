# Prediction analysis: radialCNN_UP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 67.352%; macro precision: 39.830%; macro recall: 29.668%; macro F1: 30.312%.
- Mean predicted-class confidence: 0.704; correct: 0.801; incorrect: 0.505.
- 10-bin expected calibration error: 0.0319. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 2.21; median: 1.0; rank ≤1: 67.4%, rank ≤3: 87.5%, rank ≤5: 93.6%, rank ≤10: 97.2%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| CHL | 86 | 0.000 | 0.000 | 3.37 | 0.822 |
| PSC-like | 52 | 0.000 | 0.000 | 10.29 | 0.366 |
| PGV-like | 47 | 0.000 | 0.000 | 9.30 | 0.367 |
| LHG | 29 | 0.000 | 0.000 | 7.03 | 0.323 |
| FRU-like | 26 | 0.000 | 0.000 | 6.15 | 0.648 |
| 9TY | 24 | 0.000 | 0.000 | 3.75 | 0.444 |
| UMQ-like | 24 | 0.000 | 0.000 | 36.38 | 0.355 |
| GLU-like | 22 | 0.000 | 0.000 | 5.86 | 0.658 |
| PLC | 19 | 0.000 | 0.000 | 14.47 | 0.306 |
| SEP-like | 18 | 0.000 | 0.000 | 6.28 | 0.632 |
| LMG | 17 | 0.000 | 0.000 | 12.12 | 0.316 |
| 9Z9 | 15 | 0.000 | 0.000 | 5.27 | 0.592 |
| D12-like | 15 | 0.000 | 0.000 | 5.80 | 0.428 |
| FUC | 15 | 0.000 | 0.000 | 5.80 | 0.545 |
| AJP | 12 | 0.000 | 0.000 | 8.75 | 0.442 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| ALY-like | 5 | 1.000 | 0.250 | 1.00 | 0.593 |
| NAG | 4431 | 0.985 | 0.899 | 1.04 | 0.945 |
| CLA-like | 807 | 0.953 | 0.598 | 1.14 | 0.850 |
| 2MR-like | 21 | 0.952 | 0.909 | 1.29 | 0.896 |
| EHZ | 19 | 0.947 | 0.857 | 1.37 | 0.605 |
| SF4-like | 255 | 0.941 | 0.889 | 1.40 | 0.897 |
| MG-like | 412 | 0.903 | 0.508 | 1.12 | 0.572 |
| GTP-like | 240 | 0.842 | 0.852 | 1.47 | 0.827 |
| ADP-like | 359 | 0.825 | 0.497 | 1.34 | 0.660 |
| CLR | 158 | 0.753 | 0.578 | 2.10 | 0.587 |
| AMP-like | 27 | 0.741 | 0.741 | 1.81 | 0.596 |
| Y01 | 90 | 0.733 | 0.611 | 2.08 | 0.666 |
| FES-like | 70 | 0.729 | 0.630 | 1.37 | 0.751 |
| BCR | 47 | 0.681 | 0.542 | 1.81 | 0.601 |
| GDP-like | 148 | 0.669 | 0.892 | 2.79 | 0.558 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 28 | 175 | 203 | 5.0% |
| NAG ↔ rare | 14 | 156 | 170 | 4.2% |
| ADP-like ↔ ATP-like | 32 | 106 | 138 | 3.4% |
| CLA-like ↔ rare | 15 | 121 | 136 | 3.3% |
| CA-like ↔ MG-like | 134 | 0 | 134 | 3.3% |
| BCL ↔ CLA-like | 129 | 1 | 130 | 3.2% |
| MAN-like ↔ NAG | 80 | 42 | 122 | 3.0% |
| CYC-like ↔ rare | 111 | 8 | 119 | 2.9% |
| ATP-like ↔ rare | 16 | 99 | 115 | 2.8% |
| BMA-like ↔ MAN-like | 97 | 12 | 109 | 2.7% |
| PEE-like ↔ rare | 71 | 31 | 102 | 2.5% |
| CHL ↔ CLA-like | 81 | 0 | 81 | 2.0% |
| BMA-like ↔ NAG | 72 | 7 | 79 | 1.9% |
| LMT ↔ rare | 64 | 8 | 72 | 1.8% |
| PCW-like ↔ rare | 57 | 14 | 71 | 1.7% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7QSK_L_1_FME | FME | NAG | 0.994 | 8 |
| 8DPL_R_3_BMA | BMA-like | NAG | 0.993 | 4 |
| 8DPL_Q_3_BMA | BMA-like | NAG | 0.993 | 3 |
| 8G40_3_3_BMA | BMA-like | NAG | 0.992 | 3 |
| 8DPL_P_3_BMA | BMA-like | NAG | 0.992 | 4 |
| 8G30_k_3_BMA | BMA-like | NAG | 0.991 | 4 |
| 6PDT_D_601_GLC | rare | NAG | 0.990 | 2 |
| 6PLT_A_509_UNL | UNL | NAG | 0.989 | 2 |
| 6PLT_C_504_UNL | UNL | NAG | 0.988 | 3 |
| 7PMJ_C_73_HIC | B3U-like | NAG | 0.988 | 5 |
| 8G30_c_3_BMA | BMA-like | NAG | 0.988 | 3 |
| 8G40_s_3_BMA | BMA-like | NAG | 0.987 | 4 |
| 8AA0_D_2_FRU | FRU-like | NAG | 0.986 | 7 |
| 8AA1_C_3_FRU | FRU-like | NAG | 0.986 | 7 |
| 7PTR_E_906_BGC | rare | NAG | 0.986 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
