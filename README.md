# fraud-anomaly-detection

[![ci](https://github.com/MoustafaMZaalouk/fraud-anomaly-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoustafaMZaalouk/fraud-anomaly-detection/actions/workflows/ci.yml)

Highly imbalanced credit-card fraud detection on a chronological split: an unsupervised Isolation Forest against two supervised models (balanced logistic regression and LightGBM). Scored by average precision (PR-AUC) and by how many frauds are found in a fixed budget of 200 alerts. CPU only, about 30 seconds after the 150 MB data download.

This is an AI-assisted educational project written by a student. It is not a fraud-detection product, not client work, and the data is two days of one card issuer's transactions from 2013.

## Setup
- Data: 284,807 transactions, 492 frauds (0.17%). Features `V1` to `V28` are anonymised PCA components supplied by the data provider, plus `Amount`. They have no domain meaning I can interpret.
- Split by time: first 70% of transactions train (199,364 rows, 384 frauds), last 30% test (85,443 rows, 108 frauds).
- Fixed hyperparameters, nothing tuned on the test period. 3 random seeds for the models that use randomness.
- The Isolation Forest never sees labels. A test checks that flipping the training labels leaves its scores unchanged.

## Results (test period)

| model | average precision (std over seeds) | ROC AUC | recall in top 200 (std) | precision in top 200 | AP per seed | AP bootstrap 95% (seed 0) |
|---|---|---|---|---|---|---|
| `isolation_forest_unsupervised` | 0.051 (0.011) | 0.944 | 0.056 (0.056) | 0.030 | 0.06, 0.05, 0.04 | 0.05 to 0.08 |
| `logreg_balanced` | 0.768 (0.000) | 0.979 | 0.824 (0.000) | 0.445 | 0.77, 0.77, 0.77 | 0.68 to 0.85 |
| `lightgbm` | 0.513 (0.285) | 0.868 | 0.633 (0.139) | 0.342 | 0.19, 0.65, 0.71 | 0.12 to 0.25 |

A random ranking would have AP of about 0.0013 and recall of about 0.002 in the top 200. Plot: `results/metrics.png`. Raw numbers: `results/results.json`.

## How to read this
- There are only 108 frauds in the test period, so every number here is noisy. The bootstrap interval for the logistic regression is wide (about 0.68 to 0.85 AP) and it is conditioned on one trained model.
- Balanced logistic regression has the best average precision here (0.77) and is deterministic. LightGBM is very sensitive to the random seed: AP is 0.19, 0.65 and 0.71 for seeds 0, 1 and 2. With that spread the data does not show whether LightGBM is better or worse than logistic regression, and I did not tune it to find out.
- The unsupervised Isolation Forest has a high ROC AUC (0.94) but very low AP (0.05): it ranks most normal transactions below most frauds, but the very top of its list is mostly normal transactions. ROC AUC looks good on imbalanced data even when the top of the list is poor, which is why average precision and top-200 recall are shown.
- The recall in top-200 uses an arbitrary budget of 200 alerts (0.23% of test transactions). A real alert budget would come from review cost and fraud loss, which this repo does not model.
- Only one chronological split is evaluated. Results could change with a different cut point, and two days of data say nothing about drift over months.

## Data
Not included. `make run` downloads the CSV from OpenML (dataset `creditcard`, id 1597) and checks its SHA-256 (`a57f43...d86`) before use. The dataset is commonly distributed under ODbL/DbCL, but check the provider's terms (Worldline and the ULB Machine Learning Group) before reusing it; this repo does not grant any license to the data. Please cite Dal Pozzolo, Caelen, Johnson and Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE CIDM 2015. Code here is MIT only.

## Run
```
pip install -r requirements.txt
make test     # 5 tests; downloads the dataset once (150 MB)
make smoke    # 60,000-row, 1-seed run
make run      # full run, rewrites results/
```

## Layout
`src/fraudad/` data, metrics, run | `tests/` | `results/` committed output of the last full run | `.github/workflows/ci.yml`

## License
MIT, code only. Copyright Moustafa Mouhamed Zaalouk.
