# Prediction analysis: spectral_TU.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 74.028%; macro precision: 54.444%; macro recall: 47.796%; macro F1: 48.219%.
- Mean predicted-class confidence: 0.777; correct: 0.856; incorrect: 0.554.
- 10-bin expected calibration error: 0.0372. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 1.90; median: 1.0; rank ≤1: 74.0%, rank ≤3: 90.7%, rank ≤5: 95.2%, rank ≤10: 98.3%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| FRU-like | 26 | 0.000 | 0.000 | 7.23 | 0.612 |
| UMQ-like | 24 | 0.000 | 0.000 | 16.67 | 0.525 |
| SO4-like | 19 | 0.000 | 0.000 | 5.47 | 0.414 |
| DMF-like | 18 | 0.000 | 0.000 | 8.11 | 0.448 |
| SEP-like | 18 | 0.000 | 0.000 | 4.11 | 0.620 |
| D12-like | 15 | 0.000 | 0.000 | 6.87 | 0.351 |
| FUC | 15 | 0.000 | 0.000 | 5.80 | 0.658 |
| PEF | 7 | 0.000 | 0.000 | 16.00 | 0.491 |
| DTP-like | 5 | 0.000 | 0.000 | 5.60 | 0.832 |
| PEV | 5 | 0.000 | 0.000 | 12.40 | 0.451 |
| HG-like | 4 | 0.000 | 0.000 | 5.25 | 0.470 |
| KC2-like | 3 | 0.000 | 0.000 | 4.00 | 0.757 |
| PGV-like | 47 | 0.043 | 0.065 | 5.11 | 0.450 |
| CHL | 86 | 0.047 | 0.800 | 2.21 | 0.799 |
| AJP | 12 | 0.083 | 1.000 | 7.75 | 0.443 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| 2MR-like | 21 | 1.000 | 0.955 | 1.00 | 0.905 |
| PCG-like | 8 | 1.000 | 0.533 | 1.00 | 0.735 |
| ALY-like | 5 | 1.000 | 0.333 | 1.00 | 0.952 |
| CLA-like | 807 | 0.984 | 0.755 | 1.02 | 0.899 |
| FMN-like | 37 | 0.973 | 0.818 | 1.05 | 0.976 |
| NAG | 4431 | 0.970 | 0.867 | 1.07 | 0.898 |
| SF4-like | 255 | 0.961 | 0.939 | 1.20 | 0.980 |
| SPO-like | 30 | 0.933 | 0.757 | 1.07 | 0.867 |
| NAD-like | 43 | 0.930 | 0.851 | 1.09 | 0.963 |
| GTP-like | 240 | 0.929 | 0.878 | 1.59 | 0.973 |
| AMP-like | 27 | 0.926 | 0.833 | 1.26 | 0.971 |
| CDL | 206 | 0.917 | 0.855 | 1.33 | 0.961 |
| 6EU | 24 | 0.917 | 1.000 | 4.17 | 0.985 |
| FES-like | 70 | 0.914 | 0.736 | 1.30 | 0.906 |
| ADP-like | 359 | 0.900 | 0.812 | 1.23 | 0.929 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 29 | 195 | 224 | 6.9% |
| MAN-like ↔ NAG | 167 | 49 | 216 | 6.7% |
| BMA-like ↔ NAG | 133 | 18 | 151 | 4.7% |
| MG-like ↔ ZN-like | 37 | 92 | 129 | 4.0% |
| BCL ↔ CLA-like | 105 | 9 | 114 | 3.5% |
| CA-like ↔ ZN-like | 37 | 70 | 107 | 3.3% |
| CA-like ↔ MG-like | 64 | 22 | 86 | 2.7% |
| PEE-like ↔ rare | 26 | 55 | 81 | 2.5% |
| AGS ↔ ATP-like | 55 | 24 | 79 | 2.4% |
| CHL ↔ CLA-like | 77 | 0 | 77 | 2.4% |
| CLR ↔ Y01 | 40 | 30 | 70 | 2.2% |
| CYC-like ↔ rare | 50 | 3 | 53 | 1.6% |
| ADP-like ↔ ATP-like | 22 | 27 | 49 | 1.5% |
| NAG ↔ UNL | 2 | 45 | 47 | 1.5% |
| BMA-like ↔ MAN-like | 27 | 18 | 45 | 1.4% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 6S8H_F_402_JSG | rare | CDL | 1.000 | 2 |
| 8SNB_PL_501_GTP | GTP-like | GDP-like | 0.999 | 2 |
| 7R41_d_301_3PE | PEE-like | CDL | 0.998 | 3 |
| 7R42_d_1202_3PE | PEE-like | CDL | 0.998 | 2 |
| 7EQD_O_101_07D | rare | BCL | 0.998 | 3 |
| 7R44_d_301_3PE | PEE-like | CDL | 0.998 | 3 |
| 5O09_1A_501_GDP | GDP-like | GTP-like | 0.998 | 2 |
| 7EQD_L_307_07D | rare | BCL | 0.997 | 3 |
| 6S6V_C_1101_AGS | AGS | ATP-like | 0.997 | 3 |
| 7Y4L_CB_1001_CYC | CYC-like | rare | 0.996 | 2 |
| 7EQD_S_101_07D | rare | BCL | 0.996 | 3 |
| 7Y4L_D3_1001_CYC | CYC-like | rare | 0.995 | 2 |
| 8GWA_2_404_BCL | BCL | CLA-like | 0.995 | 3 |
| 8B70_A_1002_LMT | LMT | rare | 0.995 | 24 |
| 7Y4L_BD_1001_CYC | CYC-like | rare | 0.994 | 2 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
