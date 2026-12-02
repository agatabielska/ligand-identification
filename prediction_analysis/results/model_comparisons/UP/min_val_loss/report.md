# UP model comparison (min_val_loss)

Compared 6 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-25k | 81.339% | 55.712% | 56.022% | 1.794 |
| spectral-10k | 81.096% | 55.677% | 55.230% | 1.820 |
| spectral-4k | 80.519% | 53.468% | 53.907% | 1.826 |
| spectral-2k | 79.836% | 52.122% | 52.775% | 1.808 |
| MinkLoc | 72.259% | 45.708% | 45.405% | 3.068 |
| radialCNN | 69.215% | 29.292% | 28.855% | 2.335 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 92.3% | 1.2 | 7.7% | 12.2 | +84.6% |
| HEA | 8 | 87.5% | 1.1 | 12.5% | 7.8 | +75.0% |
| FAD | 24 | 70.8% | 1.4 | 4.2% | 3.6 | +66.7% |
| PCG | 12 | 66.7% | 1.4 | 8.3% | 2.8 | +58.3% |
| LMG | 19 | 57.9% | 7.7 | 0.0% | 12.3 | +57.9% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| GTP | 589 | 56.4% | 3.1 | 90.7% | 1.3 | -34.3% |
| FES | 92 | 57.6% | 2.2 | 75.0% | 1.5 | -17.4% |
| SPO | 20 | 60.0% | 4.9 | 75.0% | 1.7 | -15.0% |
| K | 54 | 29.6% | 4.7 | 42.6% | 2.6 | -13.0% |
| GDP | 297 | 35.0% | 4.8 | 45.8% | 2.2 | -10.8% |

### MinkLoc vs spectral-10k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LMG | 19 | 57.9% | 7.7 | 31.6% | 4.8 | +26.3% |
| FUC | 8 | 25.0% | 7.8 | 0.0% | 3.4 | +25.0% |
| GLY | 5 | 20.0% | 2.4 | 0.0% | 2.2 | +20.0% |
| 9Z9 | 14 | 42.9% | 7.9 | 28.6% | 3.5 | +14.3% |
| LPE | 15 | 40.0% | 4.3 | 26.7% | 3.0 | +13.3% |

**Classes where spectral-10k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 8.2% | 5.9 | 73.5% | 1.3 | -65.3% |
| GDP | 297 | 35.0% | 4.8 | 92.9% | 1.3 | -57.9% |
| CMP | 16 | 6.2% | 2.9 | 50.0% | 2.0 | -43.8% |
| NAI | 42 | 59.5% | 1.7 | 100.0% | 1.0 | -40.5% |
| GTP | 589 | 56.4% | 3.1 | 92.9% | 1.2 | -36.5% |

### MinkLoc vs spectral-25k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LMG | 19 | 57.9% | 7.7 | 36.8% | 4.8 | +21.1% |
| GLY | 5 | 20.0% | 2.4 | 0.0% | 2.0 | +20.0% |
| EHZ | 16 | 100.0% | 1.0 | 81.2% | 1.2 | +18.8% |
| HEA | 8 | 87.5% | 1.1 | 75.0% | 1.4 | +12.5% |
| FUC | 8 | 25.0% | 7.8 | 12.5% | 3.1 | +12.5% |

**Classes where spectral-25k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 8.2% | 5.9 | 77.6% | 1.3 | -69.4% |
| GDP | 297 | 35.0% | 4.8 | 93.3% | 1.2 | -58.2% |
| LHG | 36 | 16.7% | 9.5 | 61.1% | 3.2 | -44.4% |
| NAI | 42 | 59.5% | 1.7 | 97.6% | 1.0 | -38.1% |
| GTP | 589 | 56.4% | 3.1 | 93.4% | 1.1 | -37.0% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LMG | 19 | 57.9% | 7.7 | 26.3% | 5.7 | +31.6% |
| 9TY | 24 | 50.0% | 4.3 | 25.0% | 3.1 | +25.0% |
| FUC | 8 | 25.0% | 7.8 | 0.0% | 3.5 | +25.0% |
| KCX | 9 | 55.6% | 2.0 | 33.3% | 2.1 | +22.2% |
| GLY | 5 | 20.0% | 2.4 | 0.0% | 3.6 | +20.0% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 8.2% | 5.9 | 65.3% | 1.3 | -57.1% |
| GDP | 297 | 35.0% | 4.8 | 90.2% | 1.3 | -55.2% |
| CMP | 16 | 6.2% | 2.9 | 56.2% | 2.0 | -50.0% |
| NAI | 42 | 59.5% | 1.7 | 100.0% | 1.0 | -40.5% |
| GTP | 589 | 56.4% | 3.1 | 93.0% | 1.2 | -36.7% |

### MinkLoc vs spectral-4k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LMG | 19 | 57.9% | 7.7 | 26.3% | 4.9 | +31.6% |
| FUC | 8 | 25.0% | 7.8 | 0.0% | 3.2 | +25.0% |
| GLY | 5 | 20.0% | 2.4 | 0.0% | 2.4 | +20.0% |
| EHZ | 16 | 100.0% | 1.0 | 81.2% | 1.3 | +18.8% |
| 9Z9 | 14 | 42.9% | 7.9 | 28.6% | 4.1 | +14.3% |

**Classes where spectral-4k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 8.2% | 5.9 | 73.5% | 1.3 | -65.3% |
| GDP | 297 | 35.0% | 4.8 | 91.6% | 1.2 | -56.6% |
| CMP | 16 | 6.2% | 2.9 | 50.0% | 2.0 | -43.8% |
| NAI | 42 | 59.5% | 1.7 | 97.6% | 1.0 | -38.1% |
| GTP | 589 | 56.4% | 3.1 | 92.4% | 1.2 | -36.0% |

### radialCNN vs spectral-10k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SPO | 20 | 75.0% | 1.7 | 50.0% | 1.8 | +25.0% |
| 3PH | 8 | 50.0% | 6.6 | 37.5% | 7.5 | +12.5% |
| BCR | 67 | 89.6% | 2.0 | 82.1% | 1.5 | +7.5% |
| K | 54 | 42.6% | 2.6 | 35.2% | 3.0 | +7.4% |
| NA | 35 | 8.6% | 5.2 | 2.9% | 5.3 | +5.7% |

**Classes where spectral-10k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| HEA | 8 | 12.5% | 7.8 | 100.0% | 1.0 | -87.5% |
| PQN | 13 | 7.7% | 12.2 | 92.3% | 1.2 | -84.6% |
| PCG | 12 | 8.3% | 2.8 | 91.7% | 1.1 | -83.3% |
| DGD | 11 | 0.0% | 12.0 | 81.8% | 1.8 | -81.8% |
| FAD | 24 | 4.2% | 3.6 | 83.3% | 1.2 | -79.2% |

### radialCNN vs spectral-25k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SPO | 20 | 75.0% | 1.7 | 55.0% | 1.9 | +20.0% |
| C14 | 32 | 40.6% | 2.8 | 25.0% | 9.1 | +15.6% |
| K | 54 | 42.6% | 2.6 | 29.6% | 3.5 | +13.0% |
| BCR | 67 | 89.6% | 2.0 | 80.6% | 1.3 | +9.0% |
| NA | 35 | 8.6% | 5.2 | 0.0% | 5.5 | +8.6% |

**Classes where spectral-25k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 7.7% | 12.2 | 92.3% | 1.4 | -84.6% |
| DGD | 11 | 0.0% | 12.0 | 72.7% | 3.0 | -72.7% |
| FAD | 24 | 4.2% | 3.6 | 75.0% | 1.3 | -70.8% |
| NAI | 42 | 33.3% | 4.0 | 97.6% | 1.0 | -64.3% |
| PEB | 49 | 14.3% | 4.1 | 77.6% | 1.3 | -63.3% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SPO | 20 | 75.0% | 1.7 | 55.0% | 1.7 | +20.0% |
| BCR | 67 | 89.6% | 2.0 | 70.1% | 1.6 | +19.4% |
| C14 | 32 | 40.6% | 2.8 | 28.1% | 7.3 | +12.5% |
| K | 54 | 42.6% | 2.6 | 31.5% | 3.0 | +11.1% |
| KCX | 9 | 44.4% | 2.1 | 33.3% | 2.1 | +11.1% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 7.7% | 12.2 | 92.3% | 1.1 | -84.6% |
| FAD | 24 | 4.2% | 3.6 | 87.5% | 1.1 | -83.3% |
| PCG | 12 | 8.3% | 2.8 | 91.7% | 1.1 | -83.3% |
| HEA | 8 | 12.5% | 7.8 | 87.5% | 1.1 | -75.0% |
| DGD | 11 | 0.0% | 12.0 | 72.7% | 2.2 | -72.7% |

### radialCNN vs spectral-4k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| BCR | 67 | 89.6% | 2.0 | 71.6% | 1.6 | +17.9% |
| SPO | 20 | 75.0% | 1.7 | 60.0% | 1.9 | +15.0% |
| 3PH | 8 | 50.0% | 6.6 | 37.5% | 5.8 | +12.5% |
| K | 54 | 42.6% | 2.6 | 33.3% | 3.0 | +9.3% |
| EHZ | 16 | 87.5% | 1.1 | 81.2% | 1.3 | +6.2% |

**Classes where spectral-4k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| HEA | 8 | 12.5% | 7.8 | 100.0% | 1.0 | -87.5% |
| PQN | 13 | 7.7% | 12.2 | 92.3% | 1.5 | -84.6% |
| PCG | 12 | 8.3% | 2.8 | 91.7% | 1.1 | -83.3% |
| NAI | 42 | 33.3% | 4.0 | 97.6% | 1.0 | -64.3% |
| DGD | 11 | 0.0% | 12.0 | 63.6% | 2.6 | -63.6% |

### spectral-10k vs spectral-25k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP | 16 | 50.0% | 2.0 | 25.0% | 2.6 | +25.0% |
| HEA | 8 | 100.0% | 1.0 | 75.0% | 1.4 | +25.0% |
| PCG | 12 | 91.7% | 1.1 | 66.7% | 1.3 | +25.0% |
| C14 | 32 | 46.9% | 7.1 | 25.0% | 9.1 | +21.9% |
| PGW | 17 | 29.4% | 5.0 | 11.8% | 3.8 | +17.6% |

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 9Z9 | 14 | 28.6% | 3.5 | 57.1% | 2.9 | -28.6% |
| LPE | 15 | 26.7% | 3.0 | 46.7% | 2.1 | -20.0% |
| D12 | 12 | 25.0% | 4.1 | 41.7% | 4.3 | -16.7% |
| MC3 | 44 | 36.4% | 7.5 | 50.0% | 8.5 | -13.6% |
| 3PH | 8 | 37.5% | 7.5 | 50.0% | 5.5 | -12.5% |

### spectral-10k vs spectral-2k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 77.8% | 1.4 | 33.3% | 2.1 | +44.4% |
| 9TY | 24 | 50.0% | 2.5 | 25.0% | 3.1 | +25.0% |
| PGW | 17 | 29.4% | 5.0 | 5.9% | 4.8 | +23.5% |
| ANP | 39 | 23.1% | 5.1 | 2.6% | 4.9 | +20.5% |
| C14 | 32 | 46.9% | 7.1 | 28.1% | 7.3 | +18.8% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 3PH | 8 | 37.5% | 7.5 | 50.0% | 4.6 | -12.5% |
| PGV | 29 | 6.9% | 6.0 | 17.2% | 6.8 | -10.3% |
| NAP | 13 | 53.8% | 4.2 | 61.5% | 2.2 | -7.7% |
| 9Z9 | 14 | 28.6% | 3.5 | 35.7% | 4.3 | -7.1% |
| CMP | 16 | 50.0% | 2.0 | 56.2% | 2.0 | -6.2% |

### spectral-10k vs spectral-4k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 77.8% | 1.4 | 44.4% | 2.3 | +33.3% |
| FAD | 24 | 83.3% | 1.2 | 62.5% | 1.4 | +20.8% |
| DGD | 11 | 81.8% | 1.8 | 63.6% | 2.6 | +18.2% |
| PGW | 17 | 29.4% | 5.0 | 11.8% | 3.7 | +17.6% |
| AGS | 73 | 58.9% | 1.9 | 43.8% | 1.9 | +15.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 2.9% | 5.3 | 31.4% | 4.8 | -28.6% |
| SPO | 20 | 50.0% | 1.8 | 60.0% | 1.9 | -10.0% |
| D12 | 12 | 25.0% | 4.1 | 33.3% | 4.7 | -8.3% |
| NAP | 13 | 53.8% | 4.2 | 61.5% | 2.2 | -7.7% |
| LUT | 14 | 57.1% | 1.9 | 64.3% | 2.7 | -7.1% |

### spectral-25k vs spectral-2k

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 88.9% | 1.1 | 33.3% | 2.1 | +55.6% |
| 9TY | 24 | 50.0% | 2.4 | 25.0% | 3.1 | +25.0% |
| SEP | 9 | 22.2% | 4.7 | 0.0% | 5.2 | +22.2% |
| 9Z9 | 14 | 57.1% | 2.9 | 35.7% | 4.3 | +21.4% |
| LPE | 15 | 46.7% | 2.1 | 26.7% | 3.3 | +20.0% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP | 16 | 25.0% | 2.6 | 56.2% | 2.0 | -31.2% |
| PCG | 12 | 66.7% | 1.3 | 91.7% | 1.1 | -25.0% |
| PGV | 29 | 3.4% | 6.6 | 17.2% | 6.8 | -13.8% |
| HEA | 8 | 75.0% | 1.4 | 87.5% | 1.1 | -12.5% |
| FAD | 24 | 75.0% | 1.3 | 87.5% | 1.1 | -12.5% |

### spectral-25k vs spectral-4k

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 88.9% | 1.1 | 44.4% | 2.3 | +44.4% |
| 9Z9 | 14 | 57.1% | 2.9 | 28.6% | 4.1 | +28.6% |
| LPE | 15 | 46.7% | 2.1 | 26.7% | 2.7 | +20.0% |
| AGS | 73 | 63.0% | 1.9 | 43.8% | 1.9 | +19.2% |
| PLM | 20 | 20.0% | 5.7 | 5.0% | 3.7 | +15.0% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 0.0% | 5.5 | 31.4% | 4.8 | -31.4% |
| CMP | 16 | 25.0% | 2.6 | 50.0% | 2.0 | -25.0% |
| HEA | 8 | 75.0% | 1.4 | 100.0% | 1.0 | -25.0% |
| PCG | 12 | 66.7% | 1.3 | 91.7% | 1.1 | -25.0% |
| C14 | 32 | 25.0% | 9.1 | 40.6% | 8.0 | -15.6% |

### spectral-2k vs spectral-4k

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 87.5% | 1.1 | 62.5% | 1.4 | +25.0% |
| 3PH | 8 | 50.0% | 4.6 | 37.5% | 5.8 | +12.5% |
| PGV | 29 | 17.2% | 6.8 | 6.9% | 6.1 | +10.3% |
| HEC | 31 | 87.1% | 1.2 | 77.4% | 1.3 | +9.7% |
| DGD | 11 | 72.7% | 2.2 | 63.6% | 2.6 | +9.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 5.7% | 5.6 | 31.4% | 4.8 | -25.7% |
| 9TY | 24 | 25.0% | 3.1 | 37.5% | 2.5 | -12.5% |
| HEA | 8 | 87.5% | 1.1 | 100.0% | 1.0 | -12.5% |
| C14 | 32 | 28.1% | 7.3 | 40.6% | 8.0 | -12.5% |
| SEP | 9 | 0.0% | 5.2 | 11.1% | 4.0 | -11.1% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +3.044% | +0.734 | 1443 | 1042 |
| MinkLoc | spectral-10k | -8.837% | +1.249 | 566 | 1730 |
| MinkLoc | spectral-25k | -9.080% | +1.275 | 555 | 1751 |
| MinkLoc | spectral-2k | -7.577% | +1.260 | 622 | 1620 |
| MinkLoc | spectral-4k | -8.260% | +1.242 | 586 | 1674 |
| radialCNN | spectral-10k | -11.881% | +0.515 | 420 | 1985 |
| radialCNN | spectral-25k | -12.124% | +0.541 | 429 | 2026 |
| radialCNN | spectral-2k | -10.621% | +0.527 | 424 | 1823 |
| radialCNN | spectral-4k | -11.304% | +0.509 | 427 | 1916 |
| spectral-10k | spectral-25k | -0.243% | +0.026 | 361 | 393 |
| spectral-10k | spectral-2k | +1.260% | +0.012 | 518 | 352 |
| spectral-10k | spectral-4k | +0.577% | -0.007 | 447 | 371 |
| spectral-25k | spectral-2k | +1.503% | -0.015 | 598 | 400 |
| spectral-25k | spectral-4k | +0.820% | -0.033 | 521 | 413 |
| spectral-2k | spectral-4k | -0.683% | -0.018 | 337 | 427 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
