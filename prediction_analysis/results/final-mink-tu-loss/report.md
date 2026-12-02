# Prediction analysis: final-mink-tu-loss.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 65.024%; macro precision: 42.669%; macro recall: 38.046%; macro F1: 37.529%.
- Mean predicted-class confidence: 0.811; correct: 0.891; incorrect: 0.664.
- 10-bin expected calibration error: 0.1612. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 3.69; median: 1.0; rank ≤1: 65.0%, rank ≤3: 83.8%, rank ≤5: 89.9%, rank ≤10: 94.0%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| MN | 56 | 0.000 | 0.000 | 39.45 | 0.535 |
| NA | 35 | 0.000 | 0.000 | 8.23 | 0.534 |
| PEV | 35 | 0.000 | 0.000 | 34.83 | 0.691 |
| PGV | 29 | 0.000 | 0.000 | 29.86 | 0.660 |
| LBN | 23 | 0.000 | 0.000 | 35.83 | 0.601 |
| CU | 17 | 0.000 | 0.000 | 13.29 | 0.636 |
| PGW | 17 | 0.000 | 0.000 | 9.82 | 0.668 |
| 9Z9 | 14 | 0.000 | 0.000 | 3.14 | 0.837 |
| PEF | 13 | 0.000 | 0.000 | 10.69 | 0.576 |
| FE2 | 10 | 0.000 | 0.000 | 13.30 | 0.609 |
| DTP | 8 | 0.000 | 0.000 | 28.12 | 0.765 |
| FUC | 8 | 0.000 | 0.000 | 12.12 | 0.654 |
| NI | 6 | 0.000 | 0.000 | 18.17 | 0.619 |
| PLC | 2 | 0.000 | 0.000 | 33.50 | 0.489 |
| UTP | 1 | 0.000 | 0.000 | 5.00 | 0.519 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 6EU | 13 | 1.000 | 0.929 | 1.00 | 0.935 |
| SAH | 12 | 1.000 | 1.000 | 1.00 | 0.999 |
| AJP | 2 | 1.000 | 0.182 | 1.00 | 0.963 |
| IMP | 21 | 0.952 | 0.667 | 1.19 | 0.974 |
| EHZ | 16 | 0.938 | 0.833 | 1.25 | 0.976 |
| SF4 | 329 | 0.933 | 0.962 | 1.31 | 0.964 |
| HIC | 22 | 0.909 | 0.690 | 3.32 | 0.916 |
| NAG | 4480 | 0.899 | 0.873 | 1.22 | 0.929 |
| CLA | 1106 | 0.865 | 0.807 | 1.42 | 0.932 |
| 2MR | 21 | 0.857 | 0.900 | 1.86 | 0.998 |
| CDL | 169 | 0.834 | 0.797 | 2.19 | 0.950 |
| CYC | 115 | 0.817 | 0.740 | 1.28 | 0.900 |
| NDP | 34 | 0.794 | 0.931 | 1.53 | 0.944 |
| HEM | 90 | 0.778 | 0.686 | 1.96 | 0.916 |
| FMN | 44 | 0.773 | 0.944 | 1.80 | 0.971 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 207 | 195 | 402 | 8.7% |
| MAN ↔ NAG | 132 | 104 | 236 | 5.1% |
| BMA ↔ NAG | 96 | 60 | 156 | 3.4% |
| CHL ↔ CLA | 81 | 46 | 127 | 2.8% |
| GTP ↔ rare | 113 | 4 | 117 | 2.5% |
| BCL ↔ CLA | 96 | 16 | 112 | 2.4% |
| CLA ↔ rare | 62 | 36 | 98 | 2.1% |
| CA ↔ MG | 58 | 37 | 95 | 2.1% |
| ADP ↔ GDP | 3 | 84 | 87 | 1.9% |
| MG ↔ ZN | 21 | 63 | 84 | 1.8% |
| GDP ↔ rare | 80 | 3 | 83 | 1.8% |
| ADP ↔ rare | 54 | 28 | 82 | 1.8% |
| ATP ↔ rare | 50 | 31 | 81 | 1.8% |
| GDP ↔ GTP | 46 | 27 | 73 | 1.6% |
| 3PE ↔ rare | 45 | 18 | 63 | 1.4% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 6KAD_y_608_CHL | CHL | CLA | 1.000 | 2 |
| 8AGC_L_8_GLC | rare | NAG | 1.000 | 4 |
| 6PLS_A_516_UNL | UNL | NAG | 1.000 | 11 |
| 6IGZ_6_316_CHL | CHL | CLA | 1.000 | 2 |
| 8F6C_E_1002_HEO | rare | HEA | 1.000 | 2 |
| 6KAD_y_609_CHL | CHL | CLA | 1.000 | 2 |
| 6ZXA_J_103_BCL | BCL | CLA | 1.000 | 81 |
| 6KGX_aI_201_PEB | PEB | CYC | 1.000 | 2 |
| 6KAD_7_605_CHL | CHL | CLA | 1.000 | 2 |
| 7BGY_A_801_PEV | PEV | CDL | 1.000 | 28 |
| 7M6J_D_501_GDP | GDP | ADP | 1.000 | 5 |
| 5XMI_C_501_ATP | ATP | AGS | 1.000 | 4 |
| 7VY2_f_1_FME | FME | NAG | 1.000 | 27 |
| 7PGQ_F_2902_ZN | ZN | SF4 | 1.000 | 6 |
| 6X3Z_G_3_BMA | BMA | NAG | 1.000 | 3 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
