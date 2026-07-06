"""
Backtest trading strategies using trained models.

Simulates trading based on model predictions, calculates Sharpe ratio,
max drawdown, win rate, and generates performance plots.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_histogram",
    "bb_upper", "bb_lower", "bb_mid", "bb_width",
    "volume_ratio", "return_1d", "return_5d", "return_20d",
    "volatility_20d", "close",
]


def load_models():
    """Load trained models from disk."""
    xgb_path = "models/xgboost_model.pkl"
    lgbm_path = "models/lightgbm_model.pkl"

    if not os.path.exists(xgb_path) or not os.path.exists(lgbm_path):
        raise FileNotFoundError("Trained models not found. Run train_models.py first.")

    xgb_model = joblib.load(xgb_path)
    lgbm_model = joblib.load(lgbm_path)
    return xgb_model, lgbm_model


def generate_predictions(df: pd.DataFrame, xgb_model, lgbm_model):
    """Generate ensemble predictions for the dataframe."""
    X = df[FEATURE_COLS].values

    xgb_proba = xgb_model.predict_proba(X)[:, 1]
    lgbm_proba = lgbm_model.predict_proba(X)[:, 1]

    df = df.copy()
    df["xgb_prob"] = xgb_proba
    df["lgbm_prob"] = lgbm_proba
    df["ensemble_prob"] = (xgb_proba + lgbm_proba) / 2
    df["ensemble_pred"] = (df["ensemble_prob"] >= 0.5).astype(int)

    return df


def simulate_trading(df: pd.DataFrame, top_k: int = 10,
                     position_size: float = 0.1, initial_capital: float = 100000):
    """
    Simulate trading based on top-k predictions per day.

    For each day, go long on top-k assets with highest predicted probability.
    Position is held for 1 day, then rebalanced.
    """
    df = df.sort_values("date").copy()
    daily_returns = []

    dates = sorted(df["date"].unique())
    capital = initial_capital
    equity_curve = [initial_capital]

    for date in dates:
        day_data = df[df["date"] == date].copy()
        if len(day_data) < top_k:
            daily_returns.append(0)
            equity_curve.append(capital)
            continue

        # Select top-k by ensemble probability
        top = day_data.nlargest(top_k, "ensemble_prob")

        # Actual return for the next period (use 1d return as proxy)
        avg_return = top["return_1d"].mean()
        daily_returns.append(avg_return)

        capital *= (1 + avg_return * position_size)
        equity_curve.append(capital)

    return np.array(daily_returns), np.array(equity_curve)


def calculate_metrics(daily_returns: np.ndarray, equity_curve: np.ndarray):
    """Calculate Sharpe ratio, max drawdown, win rate."""
    # Sharpe ratio (annualized, assuming 365 trading days)
    if daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365)
    else:
        sharpe = 0.0

    # Max drawdown
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / peak
    max_drawdown = drawdown.min()

    # Win rate
    win_rate = (daily_returns > 0).mean()

    # Cumulative return
    total_return = (equity_curve[-1] / equity_curve[0]) - 1

    return {
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown": f"{max_drawdown * 100:.1f}%",
        "Win Rate": f"{win_rate * 100:.1f}%",
        "Total Return": f"{total_return * 100:.1f}%",
        "Final Capital": f"${equity_curve[-1]:,.0f}",
    }


def plot_results(daily_returns, equity_curve, df, output_dir="figures"):
    """Generate and save performance plots."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Equity Curve
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(range(len(equity_curve)), equity_curve, color="#2196F3", linewidth=1.5)
    ax.fill_between(range(len(equity_curve)), equity_curve,
                    alpha=0.15, color="#2196F3")
    ax.set_title("Equity Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/equity_curve.png", dpi=150)
    plt.close()
    print(f"Saved equity curve to {output_dir}/equity_curve.png")

    # 2. Daily Returns Distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(daily_returns, bins=80, color="#4CAF50", alpha=0.7, edgecolor="white")
    ax.axvline(daily_returns.mean(), color="red", linestyle="--",
               label=f"Mean: {daily_returns.mean():.4f}")
    ax.set_title("Daily Returns Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/returns_distribution.png", dpi=150)
    plt.close()
    print(f"Saved returns distribution to {output_dir}/returns_distribution.png")

    # 3. Precision@k by Asset
    fig, ax = plt.subplots(figsize=(10, 5))
    asset_precision = df.groupby("asset").apply(
        lambda g: (g.nlargest(10, "ensemble_prob")["target"].mean()
                   if len(g) >= 10 else 0)
    ).reset_index(name="precision_at_10")
    sns.barplot(data=asset_precision, x="asset", y="precision_at_10",
                palette="viridis", ax=ax)
    ax.set_title("Precision@10 by Asset", fontsize=14, fontweight="bold")
    ax.set_ylabel("Precision@10")
    ax.set_xlabel("Asset")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/precision_by_asset.png", dpi=150)
    plt.close()
    print(f"Saved precision by asset to {output_dir}/precision_by_asset.png")

    # 4. Model Comparison Bar Chart
    comparison_path = "models/model_comparison.csv"
    if os.path.exists(comparison_path):
        comp = pd.read_csv(comparison_path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        metrics = ["Precision", "Recall", "F1"]
        colors = ["#2196F3", "#4CAF50", "#FF9800"]

        for i, (metric, color) in enumerate(zip(metrics, colors)):
            sns.barplot(data=comp, x="Model", y=metric, ax=axes[i], color=color)
            axes[i].set_title(metric, fontsize=13, fontweight="bold")
            axes[i].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_comparison.png", dpi=150)
        plt.close()
        print(f"Saved model comparison to {output_dir}/model_comparison.png")


def main():
    data_path = "data/trading_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run generate_data.py first.")
        return

    print("Loading data and models...")
    df = pd.read_csv(data_path, parse_dates=["date"])
    xgb_model, lgbm_model = load_models()

    print("Generating predictions...")
    df = generate_predictions(df, xgb_model, lgbm_model)

    print("Simulating trading strategy...")
    daily_returns, equity_curve = simulate_trading(df, top_k=10, position_size=0.1)

    metrics = calculate_metrics(daily_returns, equity_curve)
    print("\n=== Backtest Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nGenerating plots...")
    plot_results(daily_returns, equity_curve, df, output_dir="figures")

    print("\nBacktest complete.")


if __name__ == "__main__":
    main()
