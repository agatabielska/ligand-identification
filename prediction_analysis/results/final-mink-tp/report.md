# Prediction analysis: final-mink-tp.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 65.837%; macro precision: 41.590%; macro recall: 37.286%; macro F1: 37.138%.
- Mean predicted-class confidence: 0.832; correct: 0.907; incorrect: 0.686.
- 10-bin expected calibration error: 0.1732. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 3.89; median: 1.0; rank ≤1: 65.8%, rank ≤3: 83.4%, rank ≤5: 88.9%, rank ≤10: 93.4%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| MN | 56 | 0.000 | 0.000 | 53.07 | 0.526 |
| PEV | 35 | 0.000 | 0.000 | 51.17 | 0.676 |
| LBN | 23 | 0.000 | 0.000 | 37.70 | 0.650 |
| CMP | 16 | 0.000 | 0.000 | 6.00 | 0.729 |
| PEF | 13 | 0.000 | 0.000 | 17.38 | 0.594 |
| FE2 | 10 | 0.000 | 0.000 | 11.30 | 0.479 |
| SEP | 9 | 0.000 | 0.000 | 22.33 | 0.762 |
| DTP | 8 | 0.000 | 0.000 | 11.25 | 0.633 |
| FUC | 8 | 0.000 | 0.000 | 30.00 | 0.815 |
| NI | 6 | 0.000 | 0.000 | 13.00 | 0.700 |
| PLC | 2 | 0.000 | 0.000 | 41.50 | 0.538 |
| UTP | 1 | 0.000 | 0.000 | 6.00 | 0.626 |
| CU | 17 | 0.059 | 0.053 | 11.24 | 0.666 |
| PGW | 17 | 0.059 | 0.091 | 9.82 | 0.663 |
| PGV | 29 | 0.069 | 0.250 | 25.41 | 0.669 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| EHZ | 16 | 1.000 | 0.889 | 1.00 | 0.955 |
| 6EU | 13 | 1.000 | 1.000 | 1.00 | 0.967 |
| SAH | 12 | 1.000 | 1.000 | 1.00 | 0.999 |
| SF4 | 329 | 0.945 | 0.940 | 1.28 | 0.974 |
| NAG | 4480 | 0.913 | 0.852 | 1.19 | 0.951 |
| CLA | 1106 | 0.905 | 0.800 | 1.35 | 0.954 |
| 2MR | 21 | 0.905 | 1.000 | 2.24 | 0.996 |
| IMP | 21 | 0.905 | 0.633 | 1.14 | 0.999 |
| FMN | 44 | 0.886 | 0.867 | 1.61 | 0.940 |
| CDL | 169 | 0.876 | 0.796 | 1.90 | 0.971 |
| CYC | 115 | 0.861 | 0.712 | 1.23 | 0.908 |
| HEM | 90 | 0.800 | 0.632 | 1.89 | 0.902 |
| NDP | 34 | 0.794 | 0.844 | 1.76 | 0.927 |
| MG | 435 | 0.763 | 0.595 | 1.46 | 0.741 |
| CPL | 4 | 0.750 | 0.150 | 1.25 | 0.406 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 143 | 238 | 381 | 8.5% |
| MAN ↔ NAG | 138 | 104 | 242 | 5.4% |
| BMA ↔ NAG | 108 | 67 | 175 | 3.9% |
| CHL ↔ CLA | 91 | 22 | 113 | 2.5% |
| BCL ↔ CLA | 94 | 14 | 108 | 2.4% |
| ADP ↔ GDP | 3 | 100 | 103 | 2.3% |
| CA ↔ MG | 66 | 31 | 97 | 2.2% |
| MG ↔ ZN | 21 | 67 | 88 | 2.0% |
| ATP ↔ rare | 39 | 36 | 75 | 1.7% |
| GDP ↔ GTP | 36 | 39 | 75 | 1.7% |
| CLA ↔ rare | 33 | 41 | 74 | 1.6% |
| NAG ↔ UNL | 2 | 65 | 67 | 1.5% |
| GTP ↔ rare | 57 | 8 | 65 | 1.4% |
| ADP ↔ rare | 44 | 16 | 60 | 1.3% |
| 3PE ↔ rare | 39 | 18 | 57 | 1.3% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EW6_3_302_CHL | CHL | CLA | 1.000 | 2 |
| 6KAD_Y_605_CHL | CHL | CLA | 1.000 | 2 |
| 8C29_Y_307_CHL | CHL | CLA | 1.000 | 4 |
| 8C29_r_607_CHL | CHL | CLA | 1.000 | 2 |
| 7MXE_i_8_MAN | MAN | NAG | 1.000 | 12 |
| 8AGC_L_8_GLC | rare | NAG | 1.000 | 11 |
| 8EVA_A_802_PCG | PCG | NAG | 1.000 | 40 |
| 8C29_n_606_CHL | CHL | CLA | 1.000 | 2 |
| 6KAD_y_608_CHL | CHL | CLA | 1.000 | 3 |
| 6IGZ_5_301_CHL | CHL | CLA | 1.000 | 2 |
| 8C29_n_608_CHL | CHL | CLA | 1.000 | 2 |
| 6PLS_B_606_UNL | UNL | NAG | 1.000 | 10 |
| 6KAD_7_608_CHL | CHL | CLA | 1.000 | 2 |
| 6PLT_B_504_UNL | UNL | NAG | 1.000 | 3 |
| 7VY2_i_1_FME | FME | NAG | 1.000 | 7 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
