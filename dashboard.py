"""
Streamlit dashboard for live monitoring of trading predictions.

Displays latest predictions, model performance, and price charts.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="AI Trading Predictor", layout="wide")

FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_histogram",
    "bb_upper", "bb_lower", "bb_mid", "bb_width",
    "volume_ratio", "return_1d", "return_5d", "return_20d",
    "volatility_20d", "close",
]


@st.cache_data
def load_data():
    """Load trading data from CSV."""
    path = "data/trading_data.csv"
    if not os.path.exists(path):
        st.error("Data not found. Run `python generate_data.py` first.")
        st.stop()
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_resource
def load_models():
    """Load trained models."""
    xgb_path = "models/xgboost_model.pkl"
    lgbm_path = "models/lightgbm_model.pkl"
    if not os.path.exists(xgb_path) or not os.path.exists(lgbm_path):
        st.error("Models not found. Run `python train_models.py` first.")
        st.stop()
    return joblib.load(xgb_path), joblib.load(lgbm_path)


def get_predictions(df, xgb_model, lgbm_model):
    """Generate ensemble predictions."""
    X = df[FEATURE_COLS].values
    xgb_proba = xgb_model.predict_proba(X)[:, 1]
    lgbm_proba = lgbm_model.predict_proba(X)[:, 1]
    df = df.copy()
    df["ensemble_prob"] = (xgb_proba + lgbm_proba) / 2
    return df


def main():
    st.title("AI Crypto & Commodity Trading Predictor")
    st.markdown("**Author:** Jeffrey Appiagyei | **GitHub:** boakyejeff")

    # Load data and models
    df = load_data()
    xgb_model, lgbm_model = load_models()

    # Sidebar
    st.sidebar.header("Configuration")
    selected_asset = st.sidebar.selectbox("Select Asset", ["All"] + df["asset"].unique().tolist())
    top_k = st.sidebar.slider("Top K Predictions", 5, 20, 10)

    # Generate predictions
    df_pred = get_predictions(df, xgb_model, lgbm_model)

    # Filter by asset
    if selected_asset != "All":
        df_display = df_pred[df_pred["asset"] == selected_asset].copy()
    else:
        df_display = df_pred.copy()

    # Latest predictions
    st.subheader(f"Top {top_k} Predicted Risers (Latest Day)")
    latest_date = df_display["date"].max()
    latest = df_display[df_display["date"] == latest_date].nlargest(top_k, "ensemble_prob")
    st.dataframe(
        latest[["asset", "close", "ensemble_prob", "rsi_14", "macd",
                "volume_ratio", "return_1d", "target"]].style.format({
            "close": "${:,.2f}",
            "ensemble_prob": "{:.3f}",
            "rsi_14": "{:.1f}",
            "macd": "{:.4f}",
            "volume_ratio": "{:.2f}",
            "return_1d": "{:.4f}",
        }),
        use_container_width=True,
    )

    # Model performance
    st.subheader("Model Performance")
    comparison_path = "models/model_comparison.csv"
    if os.path.exists(comparison_path):
        comp = pd.read_csv(comparison_path)
        col1, col2, col3 = st.columns(3)
        for i, (_, row) in enumerate(comp.iterrows()):
            with [col1, col2, col3][i]:
                st.metric(
                    label=row["Model"],
                    value=f"P@10: {row['Precision@10']:.3f}",
                    delta=f"F1: {row['F1']:.3f}",
                )
    else:
        st.info("Run `python train_models.py` to see model comparison.")

    # Price chart
    st.subheader("Price History (Close)")
    fig, ax = plt.subplots(figsize=(14, 5))
    for asset in df_display["asset"].unique():
        asset_data = df_display[df_display["asset"] == asset]
        ax.plot(asset_data["date"], asset_data["close"], label=asset, linewidth=1.2)
    ax.set_title("Asset Prices Over Time")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # RSI chart
    st.subheader("RSI (14-day)")
    fig, ax = plt.subplots(figsize=(14, 3))
    for asset in df_display["asset"].unique():
        asset_data = df_display[df_display["asset"] == asset].dropna(subset=["rsi_14"])
        ax.plot(asset_data["date"], asset_data["rsi_14"], label=asset, linewidth=1)
    ax.axhline(70, color="red", linestyle="--", alpha=0.5)
    ax.axhline(30, color="green", linestyle="--", alpha=0.5)
    ax.set_title("RSI Over Time")
    ax.set_ylabel("RSI")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Prediction probability distribution
    st.subheader("Prediction Probability Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    for asset in df_display["asset"].unique():
        asset_data = df_display[df_display["asset"] == asset]
        ax.hist(asset_data["ensemble_prob"], bins=30, alpha=0.5, label=asset)
    ax.set_title("Ensemble Probability Distribution")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Backtest results
    st.subheader("Backtest Equity Curve")
    figures_path = "figures/equity_curve.png"
    if os.path.exists(figures_path):
        st.image(figures_path, use_container_width=True)
    else:
        st.info("Run `python backtest.py` to generate backtest results.")

    st.markdown("---")
    st.caption("Built with Streamlit | Walk-forward validated ML predictions")


if __name__ == "__main__":
    main()
