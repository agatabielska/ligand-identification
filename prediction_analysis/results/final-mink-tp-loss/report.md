# Prediction analysis: final-mink-tp-loss.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 66.026%; macro precision: 44.184%; macro recall: 38.489%; macro F1: 38.038%.
- Mean predicted-class confidence: 0.828; correct: 0.903; incorrect: 0.684.
- 10-bin expected calibration error: 0.1684. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 3.85; median: 1.0; rank ≤1: 66.0%, rank ≤3: 84.0%, rank ≤5: 89.9%, rank ≤10: 93.8%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| PEV | 35 | 0.000 | 0.000 | 51.06 | 0.664 |
| PGV | 29 | 0.000 | 0.000 | 19.69 | 0.608 |
| CU | 17 | 0.000 | 0.000 | 12.29 | 0.622 |
| PGW | 17 | 0.000 | 0.000 | 19.76 | 0.677 |
| D12 | 12 | 0.000 | 0.000 | 30.58 | 0.773 |
| FE2 | 10 | 0.000 | 0.000 | 12.50 | 0.589 |
| SEP | 9 | 0.000 | 0.000 | 23.22 | 0.671 |
| DTP | 8 | 0.000 | 0.000 | 15.75 | 0.697 |
| NI | 6 | 0.000 | 0.000 | 30.00 | 0.804 |
| PLC | 2 | 0.000 | 0.000 | 71.00 | 0.739 |
| UTP | 1 | 0.000 | 0.000 | 5.00 | 0.635 |
| MN | 56 | 0.018 | 0.071 | 39.05 | 0.496 |
| PO4 | 24 | 0.042 | 0.125 | 16.96 | 0.684 |
| LBN | 23 | 0.043 | 1.000 | 39.87 | 0.574 |
| FE | 43 | 0.070 | 0.088 | 8.72 | 0.566 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 6EU | 13 | 1.000 | 1.000 | 1.00 | 0.962 |
| SAH | 12 | 1.000 | 0.923 | 1.00 | 0.998 |
| AJP | 2 | 1.000 | 0.182 | 1.00 | 0.810 |
| IMP | 21 | 0.952 | 0.645 | 1.05 | 0.987 |
| SF4 | 329 | 0.930 | 0.930 | 1.21 | 0.970 |
| NAG | 4480 | 0.911 | 0.858 | 1.20 | 0.949 |
| CYC | 115 | 0.878 | 0.711 | 1.23 | 0.912 |
| CLA | 1106 | 0.872 | 0.796 | 1.51 | 0.940 |
| CDL | 169 | 0.870 | 0.821 | 3.53 | 0.969 |
| FMN | 44 | 0.864 | 0.884 | 1.23 | 0.939 |
| 2MR | 21 | 0.857 | 0.947 | 1.62 | 0.994 |
| EHZ | 16 | 0.812 | 1.000 | 1.25 | 0.991 |
| NDP | 34 | 0.794 | 0.818 | 1.53 | 0.979 |
| MG | 435 | 0.752 | 0.608 | 1.51 | 0.754 |
| CPL | 4 | 0.750 | 0.158 | 1.25 | 0.797 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 167 | 219 | 386 | 8.6% |
| MAN ↔ NAG | 135 | 93 | 228 | 5.1% |
| BMA ↔ NAG | 103 | 73 | 176 | 3.9% |
| CHL ↔ CLA | 88 | 26 | 114 | 2.5% |
| BCL ↔ CLA | 89 | 19 | 108 | 2.4% |
| CLA ↔ rare | 63 | 45 | 108 | 2.4% |
| ADP ↔ GDP | 5 | 96 | 101 | 2.3% |
| CA ↔ MG | 64 | 34 | 98 | 2.2% |
| MG ↔ ZN | 18 | 64 | 82 | 1.8% |
| GDP ↔ GTP | 42 | 33 | 75 | 1.7% |
| ATP ↔ GTP | 4 | 65 | 69 | 1.5% |
| GTP ↔ rare | 58 | 6 | 64 | 1.4% |
| ATP ↔ rare | 33 | 28 | 61 | 1.4% |
| NAG ↔ UNL | 1 | 59 | 60 | 1.3% |
| AGS ↔ ATP | 16 | 42 | 58 | 1.3% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7Z6Q_A_805_BCL | BCL | CDL | 1.000 | 25 |
| 6KAD_y_608_CHL | CHL | CLA | 1.000 | 5 |
| 8AGC_L_8_GLC | rare | NAG | 1.000 | 29 |
| 7EW6_5_314_CHL | CHL | CLA | 1.000 | 2 |
| 8C29_Y_307_CHL | CHL | CLA | 1.000 | 6 |
| 6XRA_Q_3_MAN | MAN | NAG | 1.000 | 12 |
| 6X3Z_G_3_BMA | BMA | NAG | 1.000 | 2 |
| 7DDQ_j_302_BCL | BCL | CLA | 1.000 | 14 |
| 6PLS_A_516_UNL | UNL | NAG | 1.000 | 10 |
| 7PIN_Y1_624_LHG | LHG | NAG | 1.000 | 41 |
| 7SUD_A_2645_TPO | rare | NAG | 1.000 | 2 |
| 6KAD_r_608_CHL | CHL | CLA | 1.000 | 2 |
| 7PBZ_J_5_MAN | MAN | NAG | 1.000 | 2 |
| 6IGZ_6_308_CHL | CHL | CLA | 1.000 | 4 |
| 7M6J_D_501_GDP | GDP | ADP | 1.000 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
