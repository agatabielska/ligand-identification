# Prediction analysis: spectral_TP.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 73.313%; macro precision: 52.633%; macro recall: 46.911%; macro F1: 46.400%.
- Mean predicted-class confidence: 0.750; correct: 0.832; incorrect: 0.527.
- 10-bin expected calibration error: 0.0189. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.95; median: 1.0; rank ≤1: 73.3%, rank ≤3: 90.4%, rank ≤5: 94.7%, rank ≤10: 98.0%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| CHL | 86 | 0.000 | 0.000 | 2.22 | 0.806 |
| PGV-like | 47 | 0.000 | 0.000 | 5.79 | 0.374 |
| FRU-like | 26 | 0.000 | 0.000 | 7.27 | 0.604 |
| UMQ-like | 24 | 0.000 | 0.000 | 17.96 | 0.488 |
| DMF-like | 18 | 0.000 | 0.000 | 7.78 | 0.391 |
| SEP-like | 18 | 0.000 | 0.000 | 4.89 | 0.582 |
| D12-like | 15 | 0.000 | 0.000 | 7.53 | 0.289 |
| FUC | 15 | 0.000 | 0.000 | 5.73 | 0.634 |
| AJP | 12 | 0.000 | 0.000 | 5.00 | 0.448 |
| PEF | 7 | 0.000 | 0.000 | 11.43 | 0.371 |
| DTP-like | 5 | 0.000 | 0.000 | 4.80 | 0.770 |
| PEV | 5 | 0.000 | 0.000 | 11.80 | 0.264 |
| HG-like | 4 | 0.000 | 0.000 | 3.75 | 0.469 |
| KC2-like | 3 | 0.000 | 0.000 | 4.33 | 0.704 |
| SO4-like | 19 | 0.053 | 1.000 | 5.32 | 0.405 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.906 |
| TPP-like | 12 | 1.000 | 0.632 | 1.00 | 0.930 |
| PCG-like | 8 | 1.000 | 0.444 | 1.00 | 0.707 |
| CLA-like | 807 | 0.985 | 0.754 | 1.05 | 0.879 |
| NAD-like | 43 | 0.977 | 0.764 | 1.02 | 0.896 |
| NAG | 4431 | 0.972 | 0.857 | 1.06 | 0.870 |
| SF4-like | 255 | 0.969 | 0.918 | 1.18 | 0.962 |
| CDL | 206 | 0.947 | 0.830 | 1.27 | 0.930 |
| FMN-like | 37 | 0.946 | 0.700 | 1.05 | 0.982 |
| SPO-like | 30 | 0.933 | 0.683 | 1.07 | 0.839 |
| LUT | 15 | 0.933 | 0.778 | 1.07 | 0.625 |
| AMP-like | 27 | 0.926 | 0.862 | 1.37 | 0.950 |
| 6EU | 24 | 0.917 | 1.000 | 3.08 | 0.949 |
| PQN | 11 | 0.909 | 0.556 | 2.82 | 0.877 |
| GTP-like | 240 | 0.908 | 0.845 | 1.47 | 0.962 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 31 | 215 | 246 | 7.4% |
| MAN-like ↔ NAG | 175 | 39 | 214 | 6.4% |
| BMA-like ↔ NAG | 150 | 11 | 161 | 4.8% |
| MG-like ↔ ZN-like | 43 | 108 | 151 | 4.5% |
| BCL ↔ CLA-like | 101 | 8 | 109 | 3.3% |
| CA-like ↔ ZN-like | 48 | 51 | 99 | 3.0% |
| AGS ↔ ATP-like | 62 | 24 | 86 | 2.6% |
| PEE-like ↔ rare | 27 | 56 | 83 | 2.5% |
| CHL ↔ CLA-like | 82 | 0 | 82 | 2.5% |
| CA-like ↔ MG-like | 64 | 12 | 76 | 2.3% |
| CLR ↔ Y01 | 49 | 25 | 74 | 2.2% |
| ADP-like ↔ ATP-like | 29 | 24 | 53 | 1.6% |
| PCW-like ↔ rare | 22 | 31 | 53 | 1.6% |
| CLR ↔ rare | 11 | 36 | 47 | 1.4% |
| NAG ↔ UNL | 1 | 43 | 44 | 1.3% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_9_101_07D | rare | BCL | 0.998 | 3 |
| 8P5W_A_1303_QSP | rare | TPP-like | 0.998 | 2 |
| 7EQD_Y_101_07D | rare | BCL | 0.998 | 4 |
| 8P5W_E_1303_QSP | rare | TPP-like | 0.998 | 2 |
| 7EQD_O_101_07D | rare | BCL | 0.997 | 3 |
| 8P5W_D_1303_QSP | rare | TPP-like | 0.997 | 2 |
| 7EQD_D_101_07D | rare | BCL | 0.997 | 3 |
| 8P5W_B_1303_QSP | rare | TPP-like | 0.996 | 2 |
| 7R41_d_301_3PE | PEE-like | CDL | 0.996 | 3 |
| 7Y4L_CB_1001_CYC | CYC-like | rare | 0.996 | 2 |
| 8B70_A_1002_LMT | LMT | rare | 0.996 | 39 |
| 8P5W_F_1303_QSP | rare | TPP-like | 0.996 | 2 |
| 8P5W_C_1303_QSP | rare | TPP-like | 0.995 | 2 |
| 7EQD_Q_101_07D | rare | BCL | 0.995 | 3 |
| 5O09_1A_501_GDP | GDP-like | GTP-like | 0.995 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
