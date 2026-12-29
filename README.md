# BTC Volatility Forecasting

I tried to beat a classic econometric model with machine learning. The classic model won.

Bitcoin's price direction is famously hard to predict, but its volatility tends to cluster — calm days follow calm days, and wild days follow wild days. This project tests two things honestly:

1. Can tomorrow's Bitcoin volatility be forecast better than just assuming "tomorrow = today"?
2. Does LightGBM beat HAR-RV, the classic model quants have used for years?

## What I did

- Downloaded Binance BTCUSDT 1-minute data — 3,591,915 rows, January 2020 to October 2026 (82 monthly files; 2,325 missing minutes detected)
- Built daily realized variance (RV) from squared 1-minute log returns — 2,496 days
- Created HAR features: log RV over daily, 5-day (weekly), and 22-day (monthly) horizons, with next day's log RV as the target
- Trained HAR-RV (linear regression) and LightGBM (8 leaves, learning rate 0.05, 200 trees) on the same features, against a naive "yesterday's RV" baseline
- Evaluated walk-forward, one day at a time from 1 January 2023 — train only on the past, predict tomorrow, retrain — giving 1,399 test forecasts, with leakage checks in the code

## Results

QLIKE loss (lower is better), walk-forward evaluation:

| Model | QLIKE | RMSE |
|---|---|---|
| HAR-RV | **0.317** | 0.000623 |
| LightGBM | 0.337 | 0.000629 |
| Naive (yesterday's RV) | 0.459 | 0.000748 |

Both models clearly beat the naive baseline — HAR-RV by about 31% on QLIKE — but LightGBM did not beat the simple linear HAR model.

## What I learned

- A well-designed feature set and the right model structure can matter more than model complexity. HAR's daily/weekly/monthly structure already captures how volatility persists.
- The evaluation metric matters: RMSE is dominated by a few extreme spike days, so QLIKE is the more honest metric for volatility forecasts.
- In time-series ML, avoiding look-ahead leakage is half the battle. Walk-forward testing and explicit leakage asserts kept the results trustworthy.
- Real data is messy: 2,325 missing minutes had to be detected and handled before any modelling.

Next, I want to try richer features (volume, jumps, overnight returns) and see if ML can close the gap.

## Repository structure

- `src/download_build_dataset.ipynb` — downloads the Binance 1-minute data and builds the dataset
- `src/rv.ipynb` — builds daily realized variance
- `src/features.py` — HAR feature construction
- `src/split.py` — walk-forward splitting with leakage checks
- `src/model.ipynb` — HAR-RV vs LightGBM vs naive baseline, evaluation
- `notebooks/EDA.ipynb` — exploratory data analysis
- `results/` — model scores and plots

Raw and processed data are not committed to this repo (`data/raw` and `data/processed` hold only `.gitkeep`); the download notebook rebuilds them.

## Reproducing

```bash
pip install -r requirements.txt
```

Then run the notebooks in order: `src/download_build_dataset.ipynb`, `src/rv.ipynb`, and finally `src/model.ipynb`.

Built with Python, Pandas, NumPy, PyArrow, Requests, scikit-learn, LightGBM, statsmodels, and Matplotlib.
