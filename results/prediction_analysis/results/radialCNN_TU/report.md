# Prediction analysis: radialCNN_TU.csv

## Overall

- Samples: 12,448; classes: 79.
- Accuracy: 60.765%; macro precision: 28.576%; macro recall: 22.604%; macro F1: 22.737%.
- Mean predicted-class confidence: 0.633; correct: 0.729; incorrect: 0.485.
- 10-bin expected calibration error: 0.0255. A smaller value means confidence is better aligned with observed accuracy.
- Mean rank of the true class: 2.73; median: 1.0; rank ≤1: 60.8%, rank ≤3: 82.1%, rank ≤5: 89.7%, rank ≤10: 95.9%.

Confidence is the CSV's predicted-class probability. The CSV does not contain the full probability vector, so this report evaluates top-class calibration, not multiclass calibration.

## Hardest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when wrong |
|---|---:|---:|---:|---:|---:|
| BMA-like | 201 | 0.000 | 0.000 | 3.43 | 0.738 |
| UNL | 108 | 0.000 | 0.000 | 4.99 | 0.597 |
| CHL | 86 | 0.000 | 0.000 | 3.65 | 0.632 |
| FME | 75 | 0.000 | 0.000 | 6.52 | 0.694 |
| POV-like | 56 | 0.000 | 0.000 | 7.98 | 0.339 |
| 6OU | 53 | 0.000 | 0.000 | 8.45 | 0.318 |
| PSC-like | 52 | 0.000 | 0.000 | 8.62 | 0.354 |
| PGV-like | 47 | 0.000 | 0.000 | 9.64 | 0.340 |
| SPM-like | 30 | 0.000 | 0.000 | 13.67 | 0.224 |
| LHG | 29 | 0.000 | 0.000 | 8.72 | 0.320 |
| B3U-like | 26 | 0.000 | 0.000 | 6.15 | 0.688 |
| FRU-like | 26 | 0.000 | 0.000 | 9.85 | 0.794 |
| 9TY | 24 | 0.000 | 0.000 | 5.17 | 0.654 |
| UMQ-like | 24 | 0.000 | 0.000 | 31.54 | 0.354 |
| GLU-like | 22 | 0.000 | 0.000 | 12.00 | 0.657 |

## Easiest classes

| Class | Support | Recall | Precision | Mean true-class rank | Confidence when correct |
|---|---:|---:|---:|---:|---:|
| NAG | 4431 | 0.946 | 0.767 | 1.15 | 0.837 |
| CLA-like | 807 | 0.906 | 0.618 | 1.18 | 0.716 |
| SF4-like | 255 | 0.898 | 0.595 | 1.81 | 0.869 |
| EHZ | 19 | 0.895 | 0.944 | 2.58 | 0.867 |
| GTP-like | 240 | 0.846 | 0.825 | 1.89 | 0.810 |
| FMN-like | 37 | 0.838 | 0.633 | 1.30 | 0.794 |
| 6EU | 24 | 0.833 | 0.833 | 4.50 | 0.646 |
| 2MR-like | 21 | 0.810 | 0.773 | 3.52 | 0.742 |
| AMP-like | 27 | 0.778 | 0.467 | 3.81 | 0.641 |
| GDP-like | 148 | 0.655 | 0.924 | 3.70 | 0.646 |
| FES-like | 70 | 0.643 | 0.402 | 2.10 | 0.669 |
| CYC-like | 245 | 0.637 | 0.716 | 2.01 | 0.749 |
| BCR | 47 | 0.617 | 0.382 | 1.66 | 0.529 |
| MG-like | 412 | 0.609 | 0.443 | 2.02 | 0.430 |
| HEM-like | 97 | 0.588 | 0.419 | 3.26 | 0.595 |

## Most confused class pairs

| Class pair | A → B | B → A | Total | Share of errors |
|---|---:|---:|---:|---:|
| NAG ↔ rare | 98 | 286 | 384 | 7.9% |
| MAN-like ↔ NAG | 267 | 4 | 271 | 5.5% |
| BMA-like ↔ NAG | 184 | 0 | 184 | 3.8% |
| MG-like ↔ ZN-like | 5 | 135 | 140 | 2.9% |
| PEE-like ↔ rare | 100 | 40 | 140 | 2.9% |
| CLA-like ↔ rare | 36 | 96 | 132 | 2.7% |
| ATP-like ↔ rare | 94 | 32 | 126 | 2.6% |
| BCL ↔ CLA-like | 122 | 1 | 123 | 2.5% |
| CA-like ↔ MG-like | 119 | 2 | 121 | 2.5% |
| ADP-like ↔ rare | 101 | 15 | 116 | 2.4% |
| CYC-like ↔ rare | 77 | 19 | 96 | 2.0% |
| PCW-like ↔ rare | 86 | 5 | 91 | 1.9% |
| MG-like ↔ NAG | 71 | 12 | 83 | 1.7% |
| MG-like ↔ SF4-like | 71 | 8 | 79 | 1.6% |
| LMT ↔ rare | 69 | 7 | 76 | 1.6% |

## Highest-confidence failures

| Sample | True class | Predicted class | Confidence | True-class rank |
|---|---|---|---:|---:|
| 7OTV_A_6101_KWT | rare | NAG | 0.979 | 2 |
| 7QN5_a_3_BMA | BMA-like | NAG | 0.977 | 3 |
| 7QSR_E_4_MAN | MAN-like | NAG | 0.976 | 3 |
| 7L06_J_3_BMA | BMA-like | NAG | 0.975 | 3 |
| 7QSK_L_1_FME | FME | NAG | 0.975 | 6 |
| 7E51_E_501_PEP | rare | NAG | 0.972 | 3 |
| 7QSL_L_1_FME | FME | NAG | 0.972 | 5 |
| 8DPL_R_3_BMA | BMA-like | NAG | 0.971 | 3 |
| 7UGN_c_3_BMA | BMA-like | NAG | 0.971 | 3 |
| 6PLT_B_504_UNL | UNL | NAG | 0.970 | 6 |
| 8AA0_K_2_FRU | FRU-like | NAG | 0.970 | 23 |
| 7E51_D_501_PEP | rare | NAG | 0.970 | 3 |
| 7TX7_A_704_AJP | AJP | NAG | 0.970 | 43 |
| 5OOC_C_73_HIC | B3U-like | NAG | 0.969 | 6 |
| 6PLT_B_511_UNL | UNL | NAG | 0.968 | 7 |

## Generated files

- `summary.json`: overall metrics.
- `per_class.csv`: class-level recall, precision, confidence, and true-class rank.
- `confusion_pairs.csv`: most frequent bidirectional class confusions.
- `worst_failures.csv`: all incorrect samples, ordered by predicted confidence.
- `confidence_bins.csv`: calibration by confidence range.
- `overview.png`: confidence, calibration, class recall, and rank plots.
- `confusion_matrix_top_classes.png`: normalized confusion matrix for the 20 most-supported classes.

Class difficulty depends on support; inspect the support column alongside recall.
