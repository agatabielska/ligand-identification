# Prediction analysis: final-mink-up-loss.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 72.259%; macro precision: 50.083%; macro recall: 45.708%; macro F1: 45.405%.
- Mean predicted-class confidence: 0.867; correct: 0.927; incorrect: 0.710.
- 10-bin expected calibration error: 0.1441. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 3.07; median: 1.0; rank ≤1: 72.3%, rank ≤3: 89.2%, rank ≤5: 92.9%, rank ≤10: 95.8%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| MN | 56 | 0.000 | 0.000 | 55.96 | 0.621 |
| PEV | 35 | 0.000 | 0.000 | 50.40 | 0.657 |
| CU | 17 | 0.000 | 0.000 | 10.47 | 0.655 |
| FE2 | 10 | 0.000 | 0.000 | 12.50 | 0.668 |
| SEP | 9 | 0.000 | 0.000 | 19.44 | 0.712 |
| DTP | 8 | 0.000 | 0.000 | 61.88 | 0.669 |
| NI | 6 | 0.000 | 0.000 | 12.50 | 0.730 |
| AJP | 2 | 0.000 | 0.000 | 3.00 | 0.412 |
| PLC | 2 | 0.000 | 0.000 | 45.00 | 0.678 |
| PGV | 29 | 0.034 | 0.167 | 21.21 | 0.678 |
| FE | 43 | 0.047 | 0.077 | 10.81 | 0.716 |
| NA | 35 | 0.057 | 0.286 | 8.03 | 0.643 |
| CMP | 16 | 0.062 | 0.333 | 2.94 | 0.722 |
| ZN | 140 | 0.071 | 0.213 | 3.98 | 0.717 |
| PEF | 13 | 0.077 | 0.250 | 12.46 | 0.693 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| IMP | 21 | 1.000 | 0.677 | 1.00 | 0.995 |
| EHZ | 16 | 1.000 | 0.889 | 1.00 | 0.947 |
| 6EU | 13 | 1.000 | 1.000 | 1.00 | 0.998 |
| SAH | 12 | 1.000 | 0.750 | 1.00 | 0.991 |
| UTP | 1 | 1.000 | 1.000 | 1.00 | 0.560 |
| NAG | 4480 | 0.973 | 0.946 | 1.09 | 0.984 |
| SF4 | 329 | 0.960 | 0.885 | 1.14 | 0.978 |
| FMN | 44 | 0.955 | 0.875 | 1.14 | 0.964 |
| 2MR | 21 | 0.952 | 1.000 | 1.24 | 0.972 |
| CDL | 169 | 0.941 | 0.855 | 1.16 | 0.966 |
| CYC | 115 | 0.939 | 0.706 | 1.07 | 0.955 |
| PQN | 13 | 0.923 | 0.750 | 1.15 | 0.945 |
| CLA | 1106 | 0.885 | 0.826 | 1.29 | 0.947 |
| HEA | 8 | 0.875 | 0.412 | 1.12 | 0.918 |
| HEM | 90 | 0.867 | 0.709 | 1.34 | 0.931 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 68 | 107 | 175 | 4.8% |
| ATP ↔ GTP | 2 | 155 | 157 | 4.3% |
| CHL ↔ CLA | 89 | 41 | 130 | 3.6% |
| CA ↔ MG | 82 | 30 | 112 | 3.1% |
| ADP ↔ GDP | 1 | 107 | 108 | 3.0% |
| BMA ↔ MAN | 62 | 45 | 107 | 2.9% |
| BCL ↔ CLA | 82 | 15 | 97 | 2.7% |
| MG ↔ ZN | 8 | 79 | 87 | 2.4% |
| MAN ↔ rare | 47 | 34 | 81 | 2.2% |
| CLA ↔ rare | 45 | 29 | 74 | 2.0% |
| ATP ↔ rare | 29 | 38 | 67 | 1.8% |
| UNL ↔ rare | 53 | 5 | 58 | 1.6% |
| DTP ↔ GTP | 0 | 57 | 57 | 1.6% |
| AGS ↔ ATP | 19 | 37 | 56 | 1.5% |
| GDP ↔ GTP | 39 | 14 | 53 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7VY2_P_102_BCL | BCL | CLA | 1.000 | 3 |
| 7EJA_R_501_CZX | rare | NAG | 1.000 | 6 |
| 6DQV_B_3002_I3P | rare | NAG | 1.000 | 2 |
| 7RSN_W_6_MAN | MAN | NAG | 1.000 | 7 |
| 6KGX_W4_201_PEB | PEB | CYC | 1.000 | 3 |
| 6KGX_VI_201_PEB | PEB | CYC | 1.000 | 2 |
| 7OCE_C_2702_E2Q | rare | NAG | 1.000 | 2 |
| 6PLT_A_509_UNL | UNL | NAG | 1.000 | 10 |
| 6KAD_1_605_CHL | CHL | CLA | 1.000 | 2 |
| 6TTF_C_1002_FBP | rare | IMP | 1.000 | 2 |
| 7DDQ_F_103_BCL | BCL | CLA | 1.000 | 2 |
| 6TTF_B_1001_LZ2 | rare | NAG | 1.000 | 7 |
| 6IGZ_6_302_CHL | CHL | CLA | 1.000 | 2 |
| 6PLU_A_516_UNL | UNL | NAG | 1.000 | 19 |
| 8ET3_A_500_AGS | AGS | ATP | 1.000 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
