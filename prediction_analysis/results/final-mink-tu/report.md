# Prediction analysis: final-mink-tu.csv

## Overall

- Samples: 13,172; classes: 91.
- Accuracy: 67.021%; macro precision: 40.639%; macro recall: 37.405%; macro F1: 36.669%.
- Mean predicted-class confidence: 0.835; correct: 0.912; incorrect: 0.680.
- 10-bin expected calibration error: 0.1650. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 4.26; median: 1.0; rank ≤1: 67.0%, rank ≤3: 83.2%, rank ≤5: 87.9%, rank ≤10: 92.3%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| MN | 56 | 0.000 | 0.000 | 54.18 | 0.473 |
| PEV | 35 | 0.000 | 0.000 | 55.29 | 0.652 |
| PGV | 29 | 0.000 | 0.000 | 24.93 | 0.657 |
| CU | 17 | 0.000 | 0.000 | 13.24 | 0.709 |
| PEF | 13 | 0.000 | 0.000 | 11.85 | 0.648 |
| D12 | 12 | 0.000 | 0.000 | 10.33 | 0.735 |
| FE2 | 10 | 0.000 | 0.000 | 14.00 | 0.522 |
| SEP | 9 | 0.000 | 0.000 | 20.89 | 0.680 |
| DTP | 8 | 0.000 | 0.000 | 38.50 | 0.640 |
| NI | 6 | 0.000 | 0.000 | 27.00 | 0.558 |
| PLC | 2 | 0.000 | 0.000 | 51.00 | 0.727 |
| UTP | 1 | 0.000 | 0.000 | 3.00 | 0.572 |
| LBN | 23 | 0.043 | 0.500 | 34.04 | 0.654 |
| FE | 43 | 0.047 | 0.062 | 12.44 | 0.531 |
| PLM | 20 | 0.050 | 0.083 | 16.25 | 0.700 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| IMP | 21 | 1.000 | 0.875 | 1.00 | 0.983 |
| 6EU | 13 | 1.000 | 0.867 | 1.00 | 0.968 |
| SAH | 12 | 1.000 | 0.923 | 1.00 | 1.000 |
| AJP | 2 | 1.000 | 0.167 | 1.00 | 0.935 |
| NAG | 4480 | 0.946 | 0.847 | 1.12 | 0.960 |
| EHZ | 16 | 0.938 | 0.882 | 1.25 | 0.933 |
| SF4 | 329 | 0.927 | 0.947 | 1.46 | 0.960 |
| 2MR | 21 | 0.905 | 0.950 | 1.52 | 0.971 |
| CLA | 1106 | 0.893 | 0.794 | 1.34 | 0.958 |
| CDL | 169 | 0.888 | 0.758 | 1.64 | 0.976 |
| FMN | 44 | 0.818 | 0.837 | 1.86 | 0.934 |
| HEM | 90 | 0.789 | 0.670 | 2.14 | 0.916 |
| MG | 435 | 0.754 | 0.574 | 1.44 | 0.732 |
| ADP | 370 | 0.751 | 0.552 | 3.66 | 0.899 |
| 7ID | 4 | 0.750 | 0.333 | 2.75 | 0.818 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 76 | 263 | 339 | 7.8% |
| MAN ↔ NAG | 155 | 82 | 237 | 5.5% |
| BMA ↔ NAG | 110 | 46 | 156 | 3.6% |
| ADP ↔ GDP | 2 | 130 | 132 | 3.0% |
| BCL ↔ CLA | 106 | 12 | 118 | 2.7% |
| CHL ↔ CLA | 91 | 27 | 118 | 2.7% |
| CA ↔ MG | 69 | 32 | 101 | 2.3% |
| ATP ↔ GTP | 4 | 85 | 89 | 2.0% |
| CLA ↔ rare | 45 | 40 | 85 | 2.0% |
| MG ↔ ZN | 15 | 70 | 85 | 2.0% |
| NAG ↔ UNL | 4 | 66 | 70 | 1.6% |
| ATP ↔ rare | 34 | 27 | 61 | 1.4% |
| ADP ↔ rare | 36 | 22 | 58 | 1.3% |
| GDP ↔ GTP | 50 | 8 | 58 | 1.3% |
| GTP ↔ rare | 44 | 12 | 56 | 1.3% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7R44_d_301_3PE | 3PE | CDL | 1.000 | 2 |
| 7EW6_5_314_CHL | CHL | CLA | 1.000 | 22 |
| 6KAD_7_608_CHL | CHL | CLA | 1.000 | 19 |
| 7PGQ_F_2902_ZN | ZN | SF4 | 1.000 | 5 |
| 6KAD_1_608_CHL | CHL | CLA | 1.000 | 2 |
| 6KAD_7_605_CHL | CHL | CLA | 1.000 | 47 |
| 6X3Z_G_7_MAN | MAN | NAG | 1.000 | 5 |
| 7Z6Q_E_406_BCL | BCL | CLA | 1.000 | 3 |
| 7R8O_Q_4_MAN | MAN | NAG | 1.000 | 3 |
| 8DMH_P_3_BMA | BMA | NAG | 1.000 | 2 |
| 6PLS_A_516_UNL | UNL | NAG | 1.000 | 3 |
| 6PLS_A_515_UNL | UNL | NAG | 1.000 | 42 |
| 6IGZ_6_308_CHL | CHL | CLA | 1.000 | 3 |
| 6LQG_F_4_BMA | BMA | NAG | 1.000 | 4 |
| 6KGX_F2_72_MEN | rare | NAG | 1.000 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
