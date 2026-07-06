"""
Generate synthetic crypto/commodity price data with technical indicators.

Creates 2000 days of OHLCV data for BTC, ETH, Gold, and Oil,
calculates technical indicators (RSI, MACD, Bollinger Bands),
and creates a binary target for 15% price rise within 24 hours.
"""

import os
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands


def generate_ohlcv(n_days: int, start_price: float, volatility: float,
                   drift: float = 0.0, seed: int = None) -> pd.DataFrame:
    """Generate synthetic OHLCV data using geometric Brownian motion."""
    if seed is not None:
        np.random.seed(seed)

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    returns = np.random.normal(drift, volatility, n_days)
    close = start_price * np.cumprod(1 + returns)

    intra_vol = volatility * 0.6
    high = close * (1 + np.abs(np.random.normal(0, intra_vol, n_days)))
    low = close * (1 - np.abs(np.random.normal(0, intra_vol, n_days)))
    open_ = low + (high - low) * np.random.uniform(0.2, 0.8, n_days)

    volume = np.random.lognormal(mean=np.log(1e9), sigma=0.5, size=n_days)

    return pd.DataFrame({
        "date": dates,
        "open": np.round(open_, 2),
        "high": np.round(high, 2),
        "low": np.round(low, 2),
        "close": np.round(close, 2),
        "volume": np.round(volume, 0).astype(int),
    })


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add RSI, MACD, and Bollinger Bands to the dataframe."""
    df = df.copy()

    # RSI (14-day)
    rsi = RSIIndicator(close=df["close"], window=14)
    df["rsi_14"] = rsi.rsi()

    # MACD (12, 26, 9)
    macd = MACD(close=df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_histogram"] = macd.macd_diff()

    # Bollinger Bands (20, 2)
    bb = BollingerBands(close=df["close"], window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]

    # Volume features
    df["volume_sma_20"] = df["volume"].rolling(window=20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma_20"]

    # Price features
    df["return_1d"] = df["close"].pct_change(1)
    df["return_5d"] = df["close"].pct_change(5)
    df["return_20d"] = df["close"].pct_change(20)
    df["volatility_20d"] = df["return_1d"].rolling(window=20).std()

    return df


def create_target(df: pd.DataFrame, threshold: float = 0.15) -> pd.DataFrame:
    """Create binary target: 1 if price rises >= threshold within 24h, else 0."""
    df = df.copy()
    future_return = df["close"].shift(-1) / df["close"] - 1
    df["target"] = (future_return >= threshold).astype(int)
    return df


def generate_all_assets(n_days: int = 2000) -> pd.DataFrame:
    """Generate data for all assets and combine."""
    assets = {
        "BTC": {"start_price": 30000, "volatility": 0.03, "drift": 0.0005, "seed": 42},
        "ETH": {"start_price": 2000, "volatility": 0.04, "drift": 0.0004, "seed": 43},
        "Gold": {"start_price": 1900, "volatility": 0.008, "drift": 0.0002, "seed": 44},
        "Oil": {"start_price": 75, "volatility": 0.02, "drift": 0.0001, "seed": 45},
    }

    frames = []
    for asset, params in assets.items():
        df = generate_ohlcv(n_days=n_days, **params)
        df["asset"] = asset
        df = add_technical_indicators(df)
        df = create_target(df, threshold=0.05)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna().reset_index(drop=True)
    return combined


def main():
    os.makedirs("data", exist_ok=True)
    print("Generating synthetic trading data...")
    df = generate_all_assets(n_days=2000)
    output_path = "data/trading_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    print(f"Assets: {df['asset'].unique().tolist()}")
    print(f"Target distribution:\n{df.groupby('asset')['target'].value_counts()}")


if __name__ == "__main__":
    main()
