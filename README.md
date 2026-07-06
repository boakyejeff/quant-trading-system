# AI Crypto & Commodity Trading Predictor

Machine learning research sandbox for ranking crypto and commodity assets by short-horizon upside. The project combines synthetic market data, technical indicators, gradient-boosted models, walk-forward validation, and a Streamlit dashboard for reviewing signals before deployment.

## Why This Project

Quant workflows are easy to overfit and hard to explain. This repo is built around a more defensible pattern: generate a reproducible market-style dataset, train models only on past windows, score the next window, and review precision, AUC, and portfolio behavior separately.

## Highlights

- Multi-asset synthetic OHLCV data with crypto and commodity regimes.
- Feature engineering for RSI, MACD, Bollinger bands, volume profile, realized volatility, and momentum.
- XGBoost, LightGBM, and ensemble comparison.
- Walk-forward backtesting with equity curve, drawdown, and return distribution plots.
- Streamlit dashboard for model diagnostics and signal review.

## Results

| Model | AUC | Precision@10 | Notes |
|---|---:|---:|---|
| XGBoost | 0.760 | 0.16 | Best ranking stability on this synthetic benchmark |
| LightGBM | 0.755 | 0.10 | Slightly weaker top-k signal quality |
| Ensemble | 0.757 | 0.13 | Useful as a smoothed baseline |

![Equity curve](figures/equity_curve.png)
![Model comparison](figures/model_comparison.png)
![Precision by asset](figures/precision_by_asset.png)

## Run Locally

```bash
pip install -r requirements.txt
python generate_data.py
python train_models.py
python backtest.py
streamlit run dashboard.py
```

## What I Would Improve Next

- Replace synthetic candles with exchange data and strict survivorship controls.
- Add transaction costs, slippage, and position limits.
- Add probabilistic calibration for position sizing.

## Author

Jeffrey Appiagyei  
PhD Candidate, Data Science and Informatics  
GitHub: [boakyejeff](https://github.com/boakyejeff)
