# UP model comparison

Compared 6 model runs on the same 12,448 test samples. Accuracy is top-1 accuracy; lower mean true-class rank is better.

## Overall results

| Model | Accuracy | Macro recall | Macro F1 | Mean true-class rank |
|---|---:|---:|---:|---:|
| spectral-full | 82.085% | 61.775% | 62.238% | 1.559 |
| spectral-10k | 80.848% | 59.545% | 60.749% | 1.600 |
| spectral-4k | 80.495% | 60.209% | 61.091% | 1.617 |
| spectral-2k | 80.125% | 58.516% | 59.508% | 1.578 |
| spectral-1k | 78.784% | 57.030% | 57.744% | 1.662 |
| radialCNN | 67.352% | 29.668% | 30.312% | 2.206 |

## Largest class-level gaps for every model pair

Per-class accuracy is recall: correct predictions divided by the true sample count for that class. Mean rank is the average position of the true class; lower is better. Highlights require at least 5 samples in the class; `class_discrepancies.csv` contains every class.

### radialCNN vs spectral-10k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| MG-like | 412 | 90.3% | 1.1 | 82.5% | 1.2 | +7.8% |
| UNL | 108 | 36.1% | 2.9 | 35.2% | 2.9 | +0.9% |

**Classes where spectral-10k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-10k recall | spectral-10k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 0.0% | 3.0 | 100.0% | 1.0 | -100.0% |
| PQN | 11 | 9.1% | 5.9 | 90.9% | 1.1 | -81.8% |
| HEA | 14 | 21.4% | 2.6 | 100.0% | 1.0 | -78.6% |
| DGD | 8 | 0.0% | 8.9 | 75.0% | 1.2 | -75.0% |
| TPP-like | 12 | 25.0% | 5.4 | 100.0% | 1.0 | -75.0% |

### radialCNN vs spectral-1k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-1k recall | spectral-1k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| MG-like | 412 | 90.3% | 1.1 | 81.8% | 1.3 | +8.5% |
| NAG | 4431 | 98.5% | 1.0 | 98.1% | 1.0 | +0.3% |

**Classes where spectral-1k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-1k recall | spectral-1k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 0.0% | 3.0 | 100.0% | 1.0 | -100.0% |
| CMP-like | 8 | 0.0% | 3.1 | 87.5% | 1.1 | -87.5% |
| PQN | 11 | 9.1% | 5.9 | 90.9% | 1.1 | -81.8% |
| HEA | 14 | 21.4% | 2.6 | 100.0% | 1.0 | -78.6% |
| TPP-like | 12 | 25.0% | 5.4 | 100.0% | 1.0 | -75.0% |

### radialCNN vs spectral-2k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| ALY-like | 5 | 100.0% | 1.0 | 80.0% | 1.2 | +20.0% |
| MG-like | 412 | 90.3% | 1.1 | 81.6% | 1.2 | +8.7% |
| EHZ | 19 | 94.7% | 1.4 | 89.5% | 1.1 | +5.3% |

**Classes where spectral-2k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP-like | 8 | 0.0% | 3.1 | 100.0% | 1.0 | -100.0% |
| PCG-like | 8 | 0.0% | 3.0 | 100.0% | 1.0 | -100.0% |
| PQN | 11 | 9.1% | 5.9 | 100.0% | 1.0 | -90.9% |
| HEA | 14 | 21.4% | 2.6 | 100.0% | 1.0 | -78.6% |
| DGD | 8 | 0.0% | 8.9 | 75.0% | 1.6 | -75.0% |

### radialCNN vs spectral-4k

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| MG-like | 412 | 90.3% | 1.1 | 84.0% | 1.2 | +6.3% |
| DMF-like | 18 | 5.6% | 5.8 | 0.0% | 8.4 | +5.6% |
| EHZ | 19 | 94.7% | 1.4 | 89.5% | 1.1 | +5.3% |
| NAG | 4431 | 98.5% | 1.0 | 98.4% | 1.0 | +0.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 0.0% | 3.0 | 100.0% | 1.0 | -100.0% |
| PQN | 11 | 9.1% | 5.9 | 100.0% | 1.0 | -90.9% |
| CMP-like | 8 | 0.0% | 3.1 | 87.5% | 1.1 | -87.5% |
| LUT | 15 | 20.0% | 2.3 | 100.0% | 1.0 | -80.0% |
| HEA | 14 | 21.4% | 2.6 | 100.0% | 1.0 | -78.6% |

### radialCNN vs spectral-full

**Classes where radialCNN has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| DMF-like | 18 | 5.6% | 5.8 | 0.0% | 3.8 | +5.6% |
| MG-like | 412 | 90.3% | 1.1 | 85.7% | 1.2 | +4.6% |
| SPM-like | 30 | 36.7% | 2.5 | 33.3% | 4.0 | +3.3% |

**Classes where spectral-full has higher recall:**

| Class | N | radialCNN recall | radialCNN mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| DGD | 8 | 0.0% | 8.9 | 100.0% | 1.0 | -100.0% |
| PQN | 11 | 9.1% | 5.9 | 100.0% | 1.0 | -90.9% |
| CMP-like | 8 | 0.0% | 3.1 | 87.5% | 1.1 | -87.5% |
| FAD-like | 16 | 12.5% | 6.8 | 93.8% | 1.1 | -81.2% |
| HEA | 14 | 21.4% | 2.6 | 100.0% | 1.0 | -78.6% |

### spectral-10k vs spectral-1k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-1k recall | spectral-1k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| B3U-like | 26 | 96.2% | 1.0 | 76.9% | 1.3 | +19.2% |
| SEP-like | 18 | 27.8% | 2.6 | 11.1% | 2.8 | +16.7% |
| PLC | 19 | 42.1% | 3.7 | 26.3% | 4.9 | +15.8% |
| LHG | 29 | 41.4% | 5.8 | 27.6% | 6.0 | +13.8% |
| FME | 75 | 74.7% | 1.5 | 61.3% | 1.8 | +13.3% |

**Classes where spectral-1k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-1k recall | spectral-1k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP-like | 8 | 62.5% | 1.4 | 87.5% | 1.1 | -25.0% |
| SPM-like | 30 | 36.7% | 7.0 | 53.3% | 2.7 | -16.7% |
| UNL | 108 | 35.2% | 2.9 | 46.3% | 2.9 | -11.1% |
| AJP | 12 | 8.3% | 5.2 | 16.7% | 4.0 | -8.3% |
| LMG | 17 | 41.2% | 3.6 | 47.1% | 4.2 | -5.9% |

### spectral-10k vs spectral-2k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| ALY-like | 5 | 100.0% | 1.0 | 80.0% | 1.2 | +20.0% |
| LUT | 15 | 86.7% | 1.2 | 73.3% | 1.3 | +13.3% |
| FAD-like | 16 | 81.2% | 1.3 | 68.8% | 1.4 | +12.5% |
| B3U-like | 26 | 96.2% | 1.0 | 84.6% | 1.2 | +11.5% |
| 9Z9 | 15 | 53.3% | 3.5 | 46.7% | 4.1 | +6.7% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP-like | 8 | 62.5% | 1.4 | 100.0% | 1.0 | -37.5% |
| SO4-like | 19 | 36.8% | 1.8 | 52.6% | 1.9 | -15.8% |
| PQN | 11 | 90.9% | 1.1 | 100.0% | 1.0 | -9.1% |
| SEP-like | 18 | 27.8% | 2.6 | 33.3% | 2.4 | -5.6% |
| CHL | 86 | 27.9% | 1.8 | 32.6% | 1.7 | -4.7% |

### spectral-10k vs spectral-4k

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| BCR | 47 | 87.2% | 1.2 | 78.7% | 1.3 | +8.5% |
| B3U-like | 26 | 96.2% | 1.0 | 88.5% | 1.1 | +7.7% |
| ZN-like | 219 | 23.7% | 2.1 | 16.4% | 2.2 | +7.3% |
| PIO | 14 | 64.3% | 2.9 | 57.1% | 3.8 | +7.1% |
| 3PH-like | 14 | 35.7% | 6.2 | 28.6% | 6.6 | +7.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SO4-like | 19 | 36.8% | 1.8 | 63.2% | 1.9 | -26.3% |
| CMP-like | 8 | 62.5% | 1.4 | 87.5% | 1.1 | -25.0% |
| SPM-like | 30 | 36.7% | 7.0 | 53.3% | 6.6 | -16.7% |
| PEF | 7 | 0.0% | 9.4 | 14.3% | 6.4 | -14.3% |
| LUT | 15 | 86.7% | 1.2 | 100.0% | 1.0 | -13.3% |

### spectral-10k vs spectral-full

**Classes where spectral-10k has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 100.0% | 1.0 | 62.5% | 2.1 | +37.5% |
| CTP-like | 29 | 72.4% | 1.8 | 62.1% | 1.6 | +10.3% |
| SPO-like | 30 | 93.3% | 1.1 | 86.7% | 1.2 | +6.7% |
| SEP-like | 18 | 27.8% | 2.6 | 22.2% | 2.1 | +5.6% |
| DMF-like | 18 | 5.6% | 4.3 | 0.0% | 3.8 | +5.6% |

**Classes where spectral-full has higher recall:**

| Class | N | spectral-10k recall | spectral-10k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SO4-like | 19 | 36.8% | 1.8 | 63.2% | 1.5 | -26.3% |
| CMP-like | 8 | 62.5% | 1.4 | 87.5% | 1.1 | -25.0% |
| DGD | 8 | 75.0% | 1.2 | 100.0% | 1.0 | -25.0% |
| PLM-like | 27 | 18.5% | 3.0 | 40.7% | 2.8 | -22.2% |
| UNL | 108 | 35.2% | 2.9 | 50.9% | 2.1 | -15.7% |

### spectral-1k vs spectral-2k

**Classes where spectral-1k has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| ALY-like | 5 | 100.0% | 1.0 | 80.0% | 1.2 | +20.0% |
| SPM-like | 30 | 53.3% | 2.7 | 40.0% | 4.7 | +13.3% |
| FAD-like | 16 | 81.2% | 1.4 | 68.8% | 1.4 | +12.5% |
| EHZ | 19 | 100.0% | 1.0 | 89.5% | 1.1 | +10.5% |
| UNL | 108 | 46.3% | 2.9 | 36.1% | 2.6 | +10.2% |

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-2k recall | spectral-2k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SEP-like | 18 | 11.1% | 2.8 | 33.3% | 2.4 | -22.2% |
| SO4-like | 19 | 31.6% | 2.3 | 52.6% | 1.9 | -21.1% |
| CHL | 86 | 18.6% | 1.9 | 32.6% | 1.7 | -14.0% |
| LHG | 29 | 27.6% | 6.0 | 41.4% | 4.7 | -13.8% |
| CMP-like | 8 | 87.5% | 1.1 | 100.0% | 1.0 | -12.5% |

### spectral-1k vs spectral-4k

**Classes where spectral-1k has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| EHZ | 19 | 100.0% | 1.0 | 89.5% | 1.1 | +10.5% |
| UNL | 108 | 46.3% | 2.9 | 37.0% | 2.6 | +9.3% |
| AJP | 12 | 16.7% | 4.0 | 8.3% | 4.3 | +8.3% |
| ZN-like | 219 | 24.7% | 2.1 | 16.4% | 2.2 | +8.2% |
| SPO-like | 30 | 96.7% | 1.1 | 90.0% | 1.1 | +6.7% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| SO4-like | 19 | 31.6% | 2.3 | 63.2% | 1.9 | -31.6% |
| LUT | 15 | 73.3% | 1.3 | 100.0% | 1.0 | -26.7% |
| SEP-like | 18 | 11.1% | 2.8 | 27.8% | 2.6 | -16.7% |
| F3S | 13 | 46.2% | 2.5 | 61.5% | 2.5 | -15.4% |
| PEF | 7 | 0.0% | 8.4 | 14.3% | 6.4 | -14.3% |

### spectral-1k vs spectral-full

**Classes where spectral-1k has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 100.0% | 1.0 | 62.5% | 2.1 | +37.5% |
| SPM-like | 30 | 53.3% | 2.7 | 33.3% | 4.0 | +20.0% |
| SPO-like | 30 | 96.7% | 1.1 | 86.7% | 1.2 | +10.0% |
| AJP | 12 | 16.7% | 4.0 | 8.3% | 3.7 | +8.3% |
| LMG | 17 | 47.1% | 4.2 | 41.2% | 4.7 | +5.9% |

**Classes where spectral-full has higher recall:**

| Class | N | spectral-1k recall | spectral-1k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| DGD | 8 | 62.5% | 1.5 | 100.0% | 1.0 | -37.5% |
| SO4-like | 19 | 31.6% | 2.3 | 63.2% | 1.5 | -31.6% |
| CHL | 86 | 18.6% | 1.9 | 43.0% | 1.6 | -24.4% |
| B3U-like | 26 | 76.9% | 1.3 | 100.0% | 1.0 | -23.1% |
| PLM-like | 27 | 18.5% | 3.4 | 40.7% | 2.8 | -22.2% |

### spectral-2k vs spectral-4k

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| CMP-like | 8 | 100.0% | 1.0 | 87.5% | 1.1 | +12.5% |
| BCR | 47 | 89.4% | 1.1 | 78.7% | 1.3 | +10.6% |
| ZN-like | 219 | 24.7% | 2.1 | 16.4% | 2.2 | +8.2% |
| PIO | 14 | 64.3% | 2.2 | 57.1% | 3.8 | +7.1% |
| 3PH-like | 14 | 35.7% | 7.4 | 28.6% | 6.6 | +7.1% |

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-4k recall | spectral-4k mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| LUT | 15 | 73.3% | 1.3 | 100.0% | 1.0 | -26.7% |
| ALY-like | 5 | 80.0% | 1.2 | 100.0% | 1.0 | -20.0% |
| PEF | 7 | 0.0% | 8.3 | 14.3% | 6.4 | -14.3% |
| SPM-like | 30 | 40.0% | 4.7 | 53.3% | 6.6 | -13.3% |
| PLM-like | 27 | 18.5% | 3.5 | 29.6% | 3.1 | -11.1% |

### spectral-2k vs spectral-full

**Classes where spectral-2k has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 100.0% | 1.0 | 62.5% | 2.1 | +37.5% |
| CMP-like | 8 | 100.0% | 1.0 | 87.5% | 1.1 | +12.5% |
| SEP-like | 18 | 33.3% | 2.4 | 22.2% | 2.1 | +11.1% |
| CTP-like | 29 | 69.0% | 2.0 | 62.1% | 1.6 | +6.9% |
| SPM-like | 30 | 40.0% | 4.7 | 33.3% | 4.0 | +6.7% |

**Classes where spectral-full has higher recall:**

| Class | N | spectral-2k recall | spectral-2k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| DGD | 8 | 75.0% | 1.6 | 100.0% | 1.0 | -25.0% |
| FAD-like | 16 | 68.8% | 1.4 | 93.8% | 1.1 | -25.0% |
| PLM-like | 27 | 18.5% | 3.5 | 40.7% | 2.8 | -22.2% |
| ALY-like | 5 | 80.0% | 1.2 | 100.0% | 1.0 | -20.0% |
| 9TY | 24 | 50.0% | 2.6 | 66.7% | 1.8 | -16.7% |

### spectral-4k vs spectral-full

**Classes where spectral-4k has higher recall:**

| Class | N | spectral-4k recall | spectral-4k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| PCG-like | 8 | 100.0% | 1.0 | 62.5% | 2.1 | +37.5% |
| SPM-like | 30 | 53.3% | 6.6 | 33.3% | 4.0 | +20.0% |
| PEF | 7 | 14.3% | 6.4 | 0.0% | 6.1 | +14.3% |
| LUT | 15 | 100.0% | 1.0 | 86.7% | 1.2 | +13.3% |
| CTP-like | 29 | 72.4% | 1.7 | 62.1% | 1.6 | +10.3% |

**Classes where spectral-full has higher recall:**

| Class | N | spectral-4k recall | spectral-4k mean rank | spectral-full recall | spectral-full mean rank | Recall gap (A−B) |
|---:|---:|---:|---:|---:|---:|---:|
| DGD | 8 | 75.0% | 1.2 | 100.0% | 1.0 | -25.0% |
| FAD-like | 16 | 75.0% | 1.3 | 93.8% | 1.1 | -18.8% |
| 9TY | 24 | 50.0% | 2.4 | 66.7% | 1.8 | -16.7% |
| UNL | 108 | 37.0% | 2.6 | 50.9% | 2.1 | -13.9% |
| BCR | 47 | 78.7% | 1.3 | 91.5% | 1.1 | -12.8% |

## Pairwise results

`a_correct_b_wrong` and `b_correct_a_wrong` count samples where only that model is correct.

| Model A | Model B | Accuracy A − B | Mean rank A − B | A correct, B wrong | B correct, A wrong |
|---|---|---:|---:|---:|---:|
| radialCNN | spectral-10k | -13.496% | +0.606 | 386 | 2066 |
| radialCNN | spectral-1k | -11.432% | +0.543 | 437 | 1860 |
| radialCNN | spectral-2k | -12.773% | +0.628 | 408 | 1998 |
| radialCNN | spectral-4k | -13.143% | +0.589 | 402 | 2038 |
| radialCNN | spectral-full | -14.733% | +0.647 | 370 | 2204 |
| spectral-10k | spectral-1k | +2.065% | -0.062 | 545 | 288 |
| spectral-10k | spectral-2k | +0.723% | +0.022 | 391 | 301 |
| spectral-10k | spectral-4k | +0.353% | -0.017 | 343 | 299 |
| spectral-10k | spectral-full | -1.237% | +0.041 | 364 | 518 |
| spectral-1k | spectral-2k | -1.342% | +0.085 | 324 | 491 |
| spectral-1k | spectral-4k | -1.711% | +0.046 | 321 | 534 |
| spectral-1k | spectral-full | -3.302% | +0.104 | 342 | 753 |
| spectral-2k | spectral-4k | -0.370% | -0.039 | 336 | 382 |
| spectral-2k | spectral-full | -1.960% | +0.019 | 374 | 618 |
| spectral-4k | spectral-full | -1.591% | +0.058 | 381 | 579 |

## Files

- `model_metrics.csv`: overall model metrics.
- `per_class_metrics.csv`: class metrics for every run, including rare classes.
- `class_discrepancies.csv`: per-class recall and mean-rank differences for every model pair.
- `pairwise_comparisons.csv`: all paired model-vs-model results.
