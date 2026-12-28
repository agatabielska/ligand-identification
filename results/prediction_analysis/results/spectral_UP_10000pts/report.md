# Prediction analysis: spectral_UP_10000pts.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 80.848%; macro precision: 67.493%; macro recall: 59.545%; macro F1: 60.749%.
- Mean predicted-class confidence: 0.840; correct: 0.900; incorrect: 0.583.
- 10-bin expected calibration error: 0.0311. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.60; median: 1.0; rank ≤1: 80.8%, rank ≤3: 94.2%, rank ≤5: 97.0%, rank ≤10: 99.0%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| UMQ-like | 24 | 0.000 | 0.000 | 14.67 | 0.698 |
| PEF | 7 | 0.000 | 0.000 | 9.43 | 0.566 |
| DTP-like | 5 | 0.000 | 0.000 | 5.00 | 0.759 |
| PEV | 5 | 0.000 | 0.000 | 12.40 | 0.332 |
| HG-like | 4 | 0.000 | 0.000 | 2.50 | 0.419 |
| FRU-like | 26 | 0.038 | 1.000 | 4.15 | 0.630 |
| DMF-like | 18 | 0.056 | 1.000 | 4.33 | 0.629 |
| AJP | 12 | 0.083 | 0.143 | 5.17 | 0.604 |
| D12-like | 15 | 0.133 | 0.087 | 4.53 | 0.457 |
| FUC | 15 | 0.133 | 0.400 | 3.93 | 0.679 |
| PLM-like | 27 | 0.185 | 0.172 | 2.96 | 0.442 |
| PGV-like | 47 | 0.191 | 0.214 | 6.60 | 0.511 |
| POV-like | 56 | 0.196 | 0.196 | 6.11 | 0.494 |
| PX4-like | 50 | 0.220 | 0.688 | 10.24 | 0.532 |
| ZN-like | 219 | 0.237 | 0.416 | 2.09 | 0.495 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAD-like | 43 | 1.000 | 0.935 | 1.00 | 0.985 |
| 2MR-like | 21 | 1.000 | 1.000 | 1.00 | 0.975 |
| HEA | 14 | 1.000 | 0.875 | 1.00 | 0.926 |
| TPP-like | 12 | 1.000 | 0.667 | 1.00 | 0.995 |
| PCG-like | 8 | 1.000 | 0.800 | 1.00 | 0.979 |
| ALY-like | 5 | 1.000 | 1.000 | 1.00 | 0.896 |
| CLA-like | 807 | 0.986 | 0.822 | 1.01 | 0.925 |
| NAG | 4431 | 0.985 | 0.960 | 1.03 | 0.972 |
| CDL | 206 | 0.976 | 0.914 | 1.21 | 0.982 |
| FMN-like | 37 | 0.973 | 0.900 | 1.03 | 0.997 |
| SF4-like | 255 | 0.973 | 0.965 | 1.12 | 0.983 |
| B3U-like | 26 | 0.962 | 0.781 | 1.04 | 0.867 |
| 6EU | 24 | 0.958 | 0.958 | 1.38 | 0.981 |
| FES-like | 70 | 0.957 | 0.848 | 1.11 | 0.966 |
| EHZ | 19 | 0.947 | 0.783 | 1.05 | 0.950 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| MG-like ↔ ZN-like | 46 | 98 | 144 | 6.0% |
| BMA-like ↔ MAN-like | 52 | 59 | 111 | 4.7% |
| CA-like ↔ MG-like | 82 | 17 | 99 | 4.2% |
| NAG ↔ rare | 16 | 80 | 96 | 4.0% |
| CA-like ↔ ZN-like | 20 | 67 | 87 | 3.6% |
| AGS ↔ ATP-like | 56 | 29 | 85 | 3.6% |
| BCL ↔ CLA-like | 70 | 4 | 74 | 3.1% |
| CYC-like ↔ rare | 63 | 5 | 68 | 2.9% |
| CHL ↔ CLA-like | 58 | 6 | 64 | 2.7% |
| UNL ↔ rare | 37 | 11 | 48 | 2.0% |
| PCW-like ↔ rare | 14 | 33 | 47 | 2.0% |
| MAN-like ↔ NAG | 11 | 35 | 46 | 1.9% |
| PEE-like ↔ rare | 21 | 23 | 44 | 1.8% |
| ADP-like ↔ ATP-like | 12 | 29 | 41 | 1.7% |
| PCW-like ↔ PEE-like | 32 | 9 | 41 | 1.7% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7EQD_F_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_I_101_07D | rare | BCL | 1.000 | 3 |
| 7EQD_D_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_S_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_O_101_07D | rare | BCL | 1.000 | 3 |
| 7QRM_J_204_UMQ | UMQ-like | LMT | 1.000 | 2 |
| 7EQD_9_101_07D | rare | BCL | 1.000 | 2 |
| 7EQD_Y_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_3_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_A_101_07D | rare | BCL | 0.999 | 2 |
| 7EQD_7_101_07D | rare | BCL | 0.999 | 3 |
| 7EQD_5_202_07D | rare | BCL | 0.999 | 2 |
| 7EQD_Q_101_07D | rare | BCL | 0.999 | 3 |
| 7Y4L_N6_1001_CYC | CYC-like | rare | 0.999 | 2 |
| 7EQD_K_101_07D | rare | BCL | 0.999 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
