# Prediction analysis: final-mink-up.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 74.901%; macro precision: 50.834%; macro recall: 47.702%; macro F1: 47.433%.
- Mean predicted-class confidence: 0.891; correct: 0.943; incorrect: 0.735.
- 10-bin expected calibration error: 0.1420. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 2.81; median: 1.0; rank ≤1: 74.9%, rank ≤3: 89.7%, rank ≤5: 93.5%, rank ≤10: 96.1%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| MN | 56 | 0.000 | 0.000 | 37.39 | 0.575 |
| PEV | 35 | 0.000 | 0.000 | 46.40 | 0.669 |
| CU | 17 | 0.000 | 0.000 | 11.41 | 0.789 |
| PEF | 13 | 0.000 | 0.000 | 24.15 | 0.781 |
| FE2 | 10 | 0.000 | 0.000 | 17.50 | 0.577 |
| SEP | 9 | 0.000 | 0.000 | 12.11 | 0.759 |
| DTP | 8 | 0.000 | 0.000 | 58.25 | 0.794 |
| NI | 6 | 0.000 | 0.000 | 19.00 | 0.889 |
| AJP | 2 | 0.000 | 0.000 | 2.00 | 0.589 |
| PLC | 2 | 0.000 | 0.000 | 51.00 | 0.930 |
| UTP | 1 | 0.000 | 0.000 | 4.00 | 0.972 |
| PGV | 29 | 0.034 | 0.200 | 15.86 | 0.728 |
| FE | 43 | 0.047 | 0.074 | 7.02 | 0.754 |
| NA | 35 | 0.086 | 0.214 | 5.49 | 0.654 |
| ZN | 140 | 0.129 | 0.254 | 3.35 | 0.661 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| IMP | 21 | 1.000 | 0.700 | 1.00 | 0.998 |
| 6EU | 13 | 1.000 | 0.929 | 1.00 | 1.000 |
| SAH | 12 | 1.000 | 0.923 | 1.00 | 0.996 |
| NAG | 4480 | 0.983 | 0.945 | 1.06 | 0.992 |
| SF4 | 329 | 0.976 | 0.947 | 1.27 | 0.991 |
| CYC | 115 | 0.939 | 0.720 | 1.07 | 0.938 |
| EHZ | 16 | 0.938 | 0.833 | 1.06 | 0.980 |
| CDL | 169 | 0.929 | 0.929 | 1.49 | 0.967 |
| CLA | 1106 | 0.918 | 0.818 | 1.20 | 0.969 |
| FAD | 24 | 0.917 | 0.846 | 1.08 | 0.832 |
| 2MR | 21 | 0.905 | 0.950 | 1.52 | 1.000 |
| FMN | 44 | 0.886 | 0.886 | 1.18 | 0.969 |
| HEA | 8 | 0.875 | 0.538 | 1.12 | 0.950 |
| MG | 435 | 0.869 | 0.618 | 1.23 | 0.858 |
| HIC | 22 | 0.864 | 0.679 | 1.18 | 0.970 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 38 | 117 | 155 | 4.7% |
| CHL ↔ CLA | 91 | 33 | 124 | 3.8% |
| ATP ↔ GTP | 2 | 106 | 108 | 3.3% |
| BCL ↔ CLA | 91 | 15 | 106 | 3.2% |
| BMA ↔ MAN | 49 | 57 | 106 | 3.2% |
| CA ↔ MG | 77 | 19 | 96 | 2.9% |
| MG ↔ ZN | 7 | 71 | 78 | 2.4% |
| ADP ↔ GDP | 1 | 74 | 75 | 2.3% |
| CLA ↔ rare | 32 | 35 | 67 | 2.0% |
| ATP ↔ rare | 33 | 33 | 66 | 2.0% |
| MAN ↔ rare | 28 | 31 | 59 | 1.8% |
| AGS ↔ ATP | 28 | 27 | 55 | 1.7% |
| NAG ↔ UNL | 1 | 52 | 53 | 1.6% |
| ADP ↔ ATP | 28 | 23 | 51 | 1.5% |
| MAN ↔ NAG | 30 | 20 | 50 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 6KGX_V2_201_PEB | PEB | CYC | 1.000 | 4 |
| 6KAD_3_609_CHL | CHL | CLA | 1.000 | 2 |
| 7VY2_Q_103_BCL | BCL | CLA | 1.000 | 61 |
| 7R44_d_301_3PE | 3PE | CDL | 1.000 | 7 |
| 7YMI_B_612_CL7 | rare | CLA | 1.000 | 5 |
| 6KGX_R2_201_PEB | PEB | CYC | 1.000 | 2 |
| 7VY2_01_101_BCL | BCL | CLA | 1.000 | 12 |
| 6PLS_A_507_UNL | UNL | CLR | 1.000 | 3 |
| 7Z6Q_A_813_BCL | BCL | CLA | 1.000 | 4 |
| 6KAD_1_605_CHL | CHL | CLA | 1.000 | 2 |
| 6KGX_N4_201_PEB | PEB | CYC | 1.000 | 2 |
| 6KGX_W1_201_PEB | PEB | CYC | 1.000 | 2 |
| 7BKC_H_502_MGD | rare | NAP | 1.000 | 5 |
| 6TTF_C_1002_FBP | rare | IMP | 1.000 | 2 |
| 7OCA_D_901_E2Q | rare | NAG | 1.000 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
