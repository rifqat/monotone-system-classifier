# Supplementary digit-classification log

Generated from MS partition classifier (k=8, spatial split).

| α | Correctly classified / N | Accuracy (%) |
|---|--------------------------|--------------|
| 0.0 | 182 / 547 | 33.3 |
| 0.1 | 182 / 547 | 33.3 |
| 0.2 | 349 / 547 | 63.8 |
| 0.3 | 272 / 547 | 49.7 |
| 0.4 | 350 / 547 | 64.0 |
| 0.5 | 402 / 547 | 73.5 |
| 0.6 | 370 / 547 | 67.6 |
| 0.7 | 370 / 547 | 67.6 |
| 0.8 | 370 / 547 | 67.6 |
| 0.9 | 370 / 547 | 67.6 |
| 1.0 | 182 / 547 | 33.3 |

Notes:
- Ground truth: digit labels 1, 3, and 5.
- Metric: in-sample MS partition signatures (paper Table 1 style).
- Classifier: majority profile on full dataset (in-sample).
- Best k=8, split_mode=spatial, threshold=4.
