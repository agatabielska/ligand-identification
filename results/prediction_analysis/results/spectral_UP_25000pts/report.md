# Prediction analysis: spectral_UP_25000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 82.254%; macro precision: 71.296%; macro recall: 59.647%; macro F1: 62.632%.
- Mean predicted-class confidence: 0.856; correct: 0.907; incorrect: 0.618.
- 10-bin expected calibration error: 0.0337. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.70; median: 1.0; rank ≤1: 82.3%, rank ≤3: 94.4%, rank ≤5: 96.9%, rank ≤10: 98.6%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FUC | 15 | 0.000 | 0.000 | 3.47 | 0.680 |
| DTP-like | 5 | 0.000 | 0.000 | 5.80 | 0.877 |
| PEV | 5 | 0.000 | 0.000 | 8.40 | 0.320 |
| HG-like | 4 | 0.000 | 0.000 | 4.50 | 0.443 |
| KC2-like | 3 | 0.000 | 0.000 | 2.33 | 0.747 |
| UMQ-like | 24 | 0.042 | 0.333 | 20.46 | 0.643 |
| DMF-like | 18 | 0.056 | 1.000 | 5.56 | 0.655 |
| D12-like | 15 | 0.067 | 0.111 | 5.73 | 0.469 |
| AJP | 12 | 0.083 | 0.200 | 4.42 | 0.659 |
| FRU-like | 26 | 0.115 | 1.000 | 4.15 | 0.536 |
| PEF | 7 | 0.143 | 0.500 | 6.00 | 0.715 |
| PLM-like | 27 | 0.185 | 0.147 | 4.15 | 0.437 |
| PX4-like | 50 | 0.220 | 0.647 | 11.92 | 0.606 |
| 6OU | 53 | 0.226 | 0.333 | 7.47 | 0.447 |
| POV-like | 56 | 0.268 | 0.246 | 9.18 | 0.556 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAD-like | 43 | 1.000 | 0.915 | 1.00 | 0.974 |
| 2MR-like | 21 | 1.000 | 1.000 | 1.00 | 0.962 |
| HEA | 14 | 1.000 | 1.000 | 1.00 | 0.905 |
| TPP-like | 12 | 1.000 | 1.000 | 1.00 | 0.881 |
| PCG-like | 8 | 1.000 | 1.000 | 1.00 | 0.974 |
| ALY-like | 5 | 1.000 | 0.714 | 1.00 | 0.951 |
| CLA-like | 807 | 0.989 | 0.844 | 1.01 | 0.944 |
| NAG | 4431 | 0.988 | 0.961 | 1.02 | 0.960 |
| FES-like | 70 | 0.986 | 0.831 | 1.03 | 0.959 |
| CDL | 206 | 0.985 | 0.875 | 1.20 | 0.960 |
| FMN-like | 37 | 0.973 | 0.973 | 1.03 | 0.952 |
| SF4-like | 255 | 0.973 | 0.980 | 1.14 | 0.954 |
| GTP-like | 240 | 0.963 | 0.931 | 1.12 | 0.965 |
| 6EU | 24 | 0.958 | 1.000 | 1.04 | 0.981 |
| ADP-like | 359 | 0.936 | 0.901 | 1.28 | 0.948 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 48 | 88 | 136 | 6.2% |
| NAG ↔ rare | 20 | 91 | 111 | 5.0% |
| BMA-like ↔ MAN-like | 48 | 62 | 110 | 5.0% |
| CA-like ↔ MG-like | 84 | 8 | 92 | 4.2% |
| CA-like ↔ ZN-like | 24 | 60 | 84 | 3.8% |
| AGS ↔ ATP-like | 57 | 23 | 80 | 3.6% |
| CYC-like ↔ rare | 68 | 2 | 70 | 3.2% |
| BCL ↔ CLA-like | 57 | 3 | 60 | 2.7% |
| CHL ↔ CLA-like | 47 | 4 | 51 | 2.3% |
| UNL ↔ rare | 45 | 5 | 50 | 2.3% |
| PCW-like ↔ rare | 18 | 24 | 42 | 1.9% |
| PEE-like ↔ rare | 14 | 26 | 40 | 1.8% |
| ATP-like ↔ rare | 11 | 26 | 37 | 1.7% |
| PCW-like ↔ PEE-like | 20 | 15 | 35 | 1.6% |
| CLA-like ↔ rare | 1 | 33 | 34 | 1.5% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_S_101_07D | rare | BCL | 0.996 | 6 |
| 7EQD_7_101_07D | rare | BCL | 0.996 | 4 |
| 7EQD_I_101_07D | rare | BCL | 0.996 | 4 |
| 7EQD_W_101_07D | rare | BCL | 0.995 | 6 |
| 7PI5_b_621_SQD | rare | PEE-like | 0.995 | 8 |
| 7EQD_F_101_07D | rare | BCL | 0.995 | 5 |
| 8SEV_C_5101_AGS | AGS | ATP-like | 0.994 | 6 |
| 8SEV_A_5101_AGS | AGS | ATP-like | 0.994 | 4 |
| 7EQD_A_101_07D | rare | BCL | 0.994 | 3 |
| 7XZH_E_902_POV | POV-like | PEE-like | 0.994 | 3 |
| 7EQD_U_101_07D | rare | BCL | 0.994 | 2 |
| 7EQD_Q_101_07D | rare | BCL | 0.994 | 8 |
| 7EQD_D_101_07D | rare | BCL | 0.993 | 7 |
| 7QSK_I_201_PC1 | PCW-like | PEE-like | 0.993 | 2 |
| 8SEV_D_5101_AGS | AGS | ATP-like | 0.993 | 6 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
