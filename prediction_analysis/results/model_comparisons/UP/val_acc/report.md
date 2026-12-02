# UP model comparison (val_acc)

Compared 6 model runs on the same 13,172 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-25k | 82.858% | 57.022% | 59.437% | 2.630 |
| spectral-10k | 82.804% | 57.637% | 59.578% | 2.706 |
| spectral-4k | 82.311% | 55.822% | 58.925% | 2.647 |
| spectral-2k | 81.673% | 54.571% | 57.226% | 2.734 |
| MinkLoc | 74.901% | 47.702% | 47.433% | 2.808 |
| radialCNN | 69.359% | 32.018% | 32.321% | 2.367 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### MinkLoc vs radialCNN

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 84.6% | 1.2 | 0.0% | 9.7 | +84.6% |
| 9Z9 | 14 | 64.3% | 2.4 | 0.0% | 4.9 | +64.3% |
| 9TY | 24 | 62.5% | 1.8 | 0.0% | 4.5 | +62.5% |
| NAP | 13 | 69.2% | 2.3 | 7.7% | 4.2 | +61.5% |
| DGD | 11 | 63.6% | 3.1 | 9.1% | 9.2 | +54.5% |

**Classes where radialCNN has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | radialCNN recall | radialCNN mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 44.4% | 2.2 | 66.7% | 3.4 | -22.2% |
| GTP | 589 | 71.6% | 3.1 | 83.4% | 1.5 | -11.7% |
| SPO | 20 | 50.0% | 3.7 | 60.0% | 2.1 | -10.0% |
| ZN | 140 | 12.9% | 3.4 | 21.4% | 2.4 | -8.6% |
| NDP | 34 | 79.4% | 3.4 | 85.3% | 1.7 | -5.9% |

### MinkLoc vs spectral-10k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 91.7% | 1.1 | 58.3% | 1.5 | +33.3% |
| GLY | 5 | 20.0% | 1.8 | 0.0% | 2.2 | +20.0% |
| PGW | 17 | 17.6% | 4.1 | 0.0% | 7.7 | +17.6% |
| NAP | 13 | 69.2% | 2.3 | 53.8% | 6.9 | +15.4% |
| EHZ | 16 | 93.8% | 1.1 | 81.2% | 1.2 | +12.5% |

**Classes where spectral-10k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 20.4% | 2.2 | 85.7% | 1.2 | -65.3% |
| GDP | 297 | 48.1% | 3.9 | 94.6% | 1.4 | -46.5% |
| BCL | 150 | 20.7% | 7.2 | 65.3% | 1.6 | -44.7% |
| F3S | 12 | 41.7% | 3.1 | 83.3% | 1.2 | -41.7% |
| LUT | 14 | 21.4% | 2.5 | 57.1% | 2.2 | -35.7% |

### MinkLoc vs spectral-25k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 91.7% | 1.1 | 54.2% | 1.8 | +37.5% |
| GLY | 5 | 20.0% | 1.8 | 0.0% | 2.8 | +20.0% |
| PGW | 17 | 17.6% | 4.1 | 0.0% | 7.6 | +17.6% |
| LPE | 15 | 40.0% | 5.4 | 26.7% | 8.1 | +13.3% |
| 3PH | 8 | 50.0% | 18.1 | 37.5% | 14.9 | +12.5% |

**Classes where spectral-25k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 20.4% | 2.2 | 85.7% | 1.2 | -65.3% |
| GDP | 297 | 48.1% | 3.9 | 95.3% | 1.3 | -47.1% |
| LUT | 14 | 21.4% | 2.5 | 64.3% | 1.4 | -42.9% |
| F3S | 12 | 41.7% | 3.1 | 83.3% | 1.2 | -41.7% |
| BCL | 150 | 20.7% | 7.2 | 59.3% | 1.8 | -38.7% |

### MinkLoc vs spectral-2k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 91.7% | 1.1 | 58.3% | 1.6 | +33.3% |
| 9Z9 | 14 | 64.3% | 2.4 | 35.7% | 3.1 | +28.6% |
| 9TY | 24 | 62.5% | 1.8 | 37.5% | 2.5 | +25.0% |
| KCX | 9 | 44.4% | 2.2 | 22.2% | 2.0 | +22.2% |
| GLY | 5 | 20.0% | 1.8 | 0.0% | 4.0 | +20.0% |

**Classes where spectral-2k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 20.4% | 2.2 | 71.4% | 1.3 | -51.0% |
| GDP | 297 | 48.1% | 3.9 | 93.6% | 1.3 | -45.5% |
| BCL | 150 | 20.7% | 7.2 | 57.3% | 2.0 | -36.7% |
| LUT | 14 | 21.4% | 2.5 | 57.1% | 2.2 | -35.7% |
| LHG | 36 | 25.0% | 6.3 | 58.3% | 6.8 | -33.3% |

### MinkLoc vs spectral-4k

**Classes where MinkLoc has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FAD | 24 | 91.7% | 1.1 | 70.8% | 1.5 | +20.8% |
| GLY | 5 | 20.0% | 1.8 | 0.0% | 3.8 | +20.0% |
| D12 | 12 | 33.3% | 4.3 | 16.7% | 7.8 | +16.7% |
| NAP | 13 | 69.2% | 2.3 | 53.8% | 9.4 | +15.4% |
| 9Z9 | 14 | 64.3% | 2.4 | 50.0% | 9.6 | +14.3% |

**Classes where spectral-4k has higher recall:**

| Class | N | MinkLoc recall | MinkLoc mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PEB | 49 | 20.4% | 2.2 | 83.7% | 1.2 | -63.3% |
| GDP | 297 | 48.1% | 3.9 | 93.9% | 1.2 | -45.8% |
| BCL | 150 | 20.7% | 7.2 | 59.3% | 1.6 | -38.7% |
| LUT | 14 | 21.4% | 2.5 | 57.1% | 3.6 | -35.7% |
| F3S | 12 | 41.7% | 3.1 | 75.0% | 1.2 | -33.3% |

### radialCNN vs spectral-10k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| K | 54 | 46.3% | 2.4 | 33.3% | 3.7 | +13.0% |
| EHZ | 16 | 93.8% | 1.1 | 81.2% | 1.2 | +12.5% |
| KCX | 9 | 66.7% | 3.4 | 55.6% | 2.1 | +11.1% |
| NA | 35 | 8.6% | 4.9 | 0.0% | 5.9 | +8.6% |

**Classes where spectral-10k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 0.0% | 9.7 | 92.3% | 1.1 | -92.3% |
| F3S | 12 | 0.0% | 8.9 | 83.3% | 1.2 | -83.3% |
| PEB | 49 | 12.2% | 5.1 | 85.7% | 1.2 | -73.5% |
| GDP | 297 | 22.9% | 3.0 | 94.6% | 1.4 | -71.7% |
| DGD | 11 | 9.1% | 9.2 | 72.7% | 2.0 | -63.6% |

### radialCNN vs spectral-25k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| 3PH | 8 | 50.0% | 10.1 | 37.5% | 14.9 | +12.5% |
| K | 54 | 46.3% | 2.4 | 35.2% | 5.4 | +11.1% |
| EHZ | 16 | 93.8% | 1.1 | 87.5% | 1.1 | +6.2% |
| LBN | 23 | 17.4% | 28.0 | 13.0% | 34.1 | +4.3% |
| NDP | 34 | 85.3% | 1.7 | 82.4% | 1.3 | +2.9% |

**Classes where spectral-25k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 0.0% | 9.7 | 84.6% | 1.2 | -84.6% |
| F3S | 12 | 0.0% | 8.9 | 83.3% | 1.2 | -83.3% |
| PEB | 49 | 12.2% | 5.1 | 85.7% | 1.2 | -73.5% |
| DGD | 11 | 9.1% | 9.2 | 81.8% | 8.0 | -72.7% |
| GDP | 297 | 22.9% | 3.0 | 95.3% | 1.3 | -72.4% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 66.7% | 3.4 | 22.2% | 2.0 | +44.4% |
| K | 54 | 46.3% | 2.4 | 31.5% | 3.4 | +14.8% |
| EHZ | 16 | 93.8% | 1.1 | 81.2% | 1.3 | +12.5% |
| ZN | 140 | 21.4% | 2.4 | 15.7% | 2.9 | +5.7% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 0.0% | 9.7 | 84.6% | 1.2 | -84.6% |
| GDP | 297 | 22.9% | 3.0 | 93.6% | 1.3 | -70.7% |
| PEB | 49 | 12.2% | 5.1 | 71.4% | 1.3 | -59.2% |
| LHG | 36 | 2.8% | 8.3 | 58.3% | 6.8 | -55.6% |
| DGD | 11 | 9.1% | 9.2 | 63.6% | 5.5 | -54.5% |

### radialCNN vs spectral-4k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 66.7% | 3.4 | 33.3% | 1.7 | +33.3% |
| K | 54 | 46.3% | 2.4 | 29.6% | 3.1 | +16.7% |
| EHZ | 16 | 93.8% | 1.1 | 81.2% | 1.2 | +12.5% |
| NA | 35 | 8.6% | 4.9 | 0.0% | 4.3 | +8.6% |
| ZN | 140 | 21.4% | 2.4 | 20.7% | 2.5 | +0.7% |

**Classes where spectral-4k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PQN | 13 | 0.0% | 9.7 | 84.6% | 1.2 | -84.6% |
| F3S | 12 | 0.0% | 8.9 | 75.0% | 1.2 | -75.0% |
| PEB | 49 | 12.2% | 5.1 | 83.7% | 1.2 | -71.4% |
| GDP | 297 | 22.9% | 3.0 | 93.9% | 1.2 | -71.0% |
| DGD | 11 | 9.1% | 9.2 | 72.7% | 2.2 | -63.6% |

### spectral-10k vs spectral-25k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LMG | 19 | 52.6% | 7.5 | 36.8% | 7.6 | +15.8% |
| POV | 46 | 69.6% | 15.3 | 56.5% | 10.9 | +13.0% |
| CMP | 16 | 37.5% | 1.7 | 25.0% | 2.0 | +12.5% |
| 3PH | 8 | 50.0% | 17.0 | 37.5% | 14.9 | +12.5% |
| LBN | 23 | 21.7% | 22.2 | 13.0% | 34.1 | +8.7% |

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-25k recall | spectral-25k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FUC | 8 | 37.5% | 2.5 | 62.5% | 2.2 | -25.0% |
| D12 | 12 | 25.0% | 5.7 | 41.7% | 10.2 | -16.7% |
| SEP | 9 | 11.1% | 3.0 | 22.2% | 6.6 | -11.1% |
| KCX | 9 | 55.6% | 2.1 | 66.7% | 1.3 | -11.1% |
| DGD | 11 | 72.7% | 2.0 | 81.8% | 8.0 | -9.1% |

### spectral-10k vs spectral-2k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| F3S | 12 | 83.3% | 1.2 | 50.0% | 1.5 | +33.3% |
| KCX | 9 | 55.6% | 2.1 | 22.2% | 2.0 | +33.3% |
| PO4 | 24 | 41.7% | 2.4 | 16.7% | 7.5 | +25.0% |
| 9TY | 24 | 62.5% | 1.8 | 37.5% | 2.5 | +25.0% |
| 9Z9 | 14 | 57.1% | 3.1 | 35.7% | 3.1 | +21.4% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 0.0% | 5.9 | 31.4% | 4.5 | -31.4% |
| C14 | 32 | 15.6% | 31.3 | 34.4% | 24.2 | -18.8% |
| HEA | 8 | 87.5% | 1.1 | 100.0% | 1.0 | -12.5% |
| NAP | 13 | 53.8% | 6.9 | 61.5% | 3.9 | -7.7% |
| PGV | 29 | 10.3% | 17.0 | 17.2% | 20.6 | -6.9% |

### spectral-10k vs spectral-4k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 55.6% | 2.1 | 33.3% | 1.7 | +22.2% |
| PCG | 12 | 91.7% | 1.2 | 75.0% | 1.3 | +16.7% |
| POV | 46 | 69.6% | 15.3 | 56.5% | 17.7 | +13.0% |
| PO4 | 24 | 41.7% | 2.4 | 29.2% | 4.0 | +12.5% |
| FUC | 8 | 37.5% | 2.5 | 25.0% | 2.6 | +12.5% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PGW | 17 | 0.0% | 7.7 | 17.6% | 5.4 | -17.6% |
| HEA | 8 | 87.5% | 1.1 | 100.0% | 1.0 | -12.5% |
| FAD | 24 | 58.3% | 1.5 | 70.8% | 1.5 | -12.5% |
| PTY | 47 | 36.2% | 20.4 | 42.6% | 19.1 | -6.4% |
| CMP | 16 | 37.5% | 1.7 | 43.8% | 2.4 | -6.2% |

### spectral-25k vs spectral-2k

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| KCX | 9 | 66.7% | 1.3 | 22.2% | 2.0 | +44.4% |
| FUC | 8 | 62.5% | 2.2 | 25.0% | 3.0 | +37.5% |
| F3S | 12 | 83.3% | 1.2 | 50.0% | 1.5 | +33.3% |
| PO4 | 24 | 45.8% | 2.1 | 16.7% | 7.5 | +29.2% |
| 9Z9 | 14 | 57.1% | 2.9 | 35.7% | 3.1 | +21.4% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 5.7% | 4.8 | 31.4% | 4.5 | -25.7% |
| C14 | 32 | 18.8% | 37.2 | 34.4% | 24.2 | -15.6% |
| 3PH | 8 | 37.5% | 14.9 | 50.0% | 4.9 | -12.5% |
| HEA | 8 | 87.5% | 1.2 | 100.0% | 1.0 | -12.5% |
| POV | 46 | 56.5% | 10.9 | 67.4% | 14.5 | -10.9% |

### spectral-25k vs spectral-4k

**Classes where spectral-25k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| FUC | 8 | 62.5% | 2.2 | 25.0% | 2.6 | +37.5% |
| KCX | 9 | 66.7% | 1.3 | 33.3% | 1.7 | +33.3% |
| D12 | 12 | 41.7% | 10.2 | 16.7% | 7.8 | +25.0% |
| PO4 | 24 | 45.8% | 2.1 | 29.2% | 4.0 | +16.7% |
| SEP | 9 | 22.2% | 6.6 | 11.1% | 7.1 | +11.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-25k recall | spectral-25k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP | 16 | 25.0% | 2.0 | 43.8% | 2.4 | -18.8% |
| PGW | 17 | 0.0% | 7.6 | 17.6% | 5.4 | -17.6% |
| FAD | 24 | 54.2% | 1.8 | 70.8% | 1.5 | -16.7% |
| LMG | 19 | 36.8% | 7.6 | 52.6% | 11.6 | -15.8% |
| LBN | 23 | 13.0% | 34.1 | 26.1% | 28.5 | -13.0% |

### spectral-2k vs spectral-4k

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| NA | 35 | 31.4% | 4.5 | 0.0% | 4.3 | +31.4% |
| C14 | 32 | 34.4% | 24.2 | 12.5% | 25.2 | +21.9% |
| CHL | 121 | 45.5% | 2.8 | 33.1% | 2.7 | +12.4% |
| POV | 46 | 67.4% | 14.5 | 56.5% | 17.7 | +10.9% |
| PCG | 12 | 83.3% | 1.2 | 75.0% | 1.3 | +8.3% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| F3S | 12 | 50.0% | 1.5 | 75.0% | 1.2 | -25.0% |
| CMP | 16 | 18.8% | 2.4 | 43.8% | 2.4 | -25.0% |
| LMG | 19 | 31.6% | 11.5 | 52.6% | 11.6 | -21.1% |
| 9TY | 24 | 37.5% | 2.5 | 58.3% | 2.0 | -20.8% |
| 9Z9 | 14 | 35.7% | 3.1 | 50.0% | 9.6 | -14.3% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| MinkLoc | radialCNN | +5.542% | +0.441 | 1518 | 788 |
| MinkLoc | spectral-10k | -7.903% | +0.102 | 558 | 1599 |
| MinkLoc | spectral-25k | -7.956% | +0.178 | 556 | 1604 |
| MinkLoc | spectral-2k | -6.772% | +0.074 | 633 | 1525 |
| MinkLoc | spectral-4k | -7.410% | +0.161 | 588 | 1564 |
| radialCNN | spectral-10k | -13.445% | -0.339 | 422 | 2193 |
| radialCNN | spectral-25k | -13.498% | -0.263 | 432 | 2210 |
| radialCNN | spectral-2k | -12.314% | -0.367 | 456 | 2078 |
| radialCNN | spectral-4k | -12.952% | -0.280 | 453 | 2159 |
| spectral-10k | spectral-25k | -0.053% | +0.075 | 356 | 363 |
| spectral-10k | spectral-2k | +1.131% | -0.028 | 503 | 354 |
| spectral-10k | spectral-4k | +0.493% | +0.059 | 394 | 329 |
| spectral-25k | spectral-2k | +1.184% | -0.104 | 562 | 406 |
| spectral-25k | spectral-4k | +0.547% | -0.017 | 475 | 403 |
| spectral-2k | spectral-4k | -0.638% | +0.087 | 345 | 429 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
