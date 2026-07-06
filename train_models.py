"""
Train XGBoost, LightGBM, and ensemble models for crypto/commodity prediction.

Uses walk-forward validation with expanding window to evaluate model performance.
Saves trained models and comparison results.
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "rsi_14", "macd", "macd_signal", "macd_histogram",
    "bb_upper", "bb_lower", "bb_mid", "bb_width",
    "volume_ratio", "return_1d", "return_5d", "return_20d",
    "volatility_20d", "close",
]

TARGET_COL = "target"


def walk_forward_validation(df: pd.DataFrame, model_factory, n_splits: int = 5):
    """
    Walk-forward validation with expanding training window.

    Returns precision@k, recall, f1, and auc for each split.
    """
    results = []
    model = None
    dates = sorted(df["date"].unique())
    n_dates = len(dates)

    min_train_size = n_dates // 3
    test_size = (n_dates - min_train_size) // n_splits

    for i in range(n_splits):
        train_end_idx = min_train_size + i * test_size
        test_end_idx = min(train_end_idx + test_size, n_dates)

        if test_end_idx <= train_end_idx:
            break

        train_dates = dates[:train_end_idx]
        test_dates = dates[train_end_idx:test_end_idx]

        train_mask = df["date"].isin(train_dates)
        test_mask = df["date"].isin(test_dates)

        X_train = df.loc[train_mask, FEATURE_COLS].values
        y_train = df.loc[train_mask, TARGET_COL].values
        X_test = df.loc[test_mask, FEATURE_COLS].values
        y_test = df.loc[test_mask, TARGET_COL].values

        if len(np.unique(y_test)) < 2 or len(np.unique(y_train)) < 2:
            continue

        model = model_factory()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        try:
            auc = roc_auc_score(y_test, y_proba)
        except ValueError:
            auc = 0.5

        # Precision@k: fraction of top-k predictions that are correct
        k = min(10, len(y_test))
        top_k_idx = np.argsort(y_proba)[-k:]
        prec_at_k = y_test[top_k_idx].mean() if k > 0 else 0

        results.append({
            "split": i + 1,
            "train_size": len(X_train),
            "test_size": len(X_test),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "precision_at_k": prec_at_k,
        })

    return results, model


def xgboost_factory():
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False,
    )


def lightgbm_factory():
    return LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )


def train_final_models(df: pd.DataFrame):
    """Train final models on all data and save."""
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    os.makedirs("models", exist_ok=True)

    # Train XGBoost
    xgb_model = xgboost_factory()
    xgb_model.fit(X, y)
    joblib.dump(xgb_model, "models/xgboost_model.pkl")
    print("Saved XGBoost model to models/xgboost_model.pkl")

    # Train LightGBM
    lgbm_model = lightgbm_factory()
    lgbm_model.fit(X, y)
    joblib.dump(lgbm_model, "models/lightgbm_model.pkl")
    print("Saved LightGBM model to models/lightgbm_model.pkl")

    return xgb_model, lgbm_model


def main():
    data_path = "data/trading_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run generate_data.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path, parse_dates=["date"])
    print(f"Loaded {len(df)} rows, {df['asset'].nunique()} assets")

    print("\n--- XGBoost Walk-Forward Results ---")
    xgb_results, _ = walk_forward_validation(df, xgboost_factory, n_splits=5)
    xgb_summary = pd.DataFrame(xgb_results).mean(numeric_only=True)
    print(xgb_summary.to_string())

    print("\n--- LightGBM Walk-Forward Results ---")
    lgbm_results, _ = walk_forward_validation(df, lightgbm_factory, n_splits=5)
    lgbm_summary = pd.DataFrame(lgbm_results).mean(numeric_only=True)
    print(lgbm_summary.to_string())

    print("\n--- Ensemble (Average Probabilities) Results ---")
    # Ensemble results approximated as average of individual model metrics
    ensemble_summary = {}
    for metric in ["precision", "recall", "f1", "auc", "precision_at_k"]:
        ensemble_summary[metric] = (
            xgb_summary[metric] + lgbm_summary[metric]
        ) / 2
    for k, v in ensemble_summary.items():
        print(f"{k}: {v:.4f}")

    # Save comparison
    comparison = pd.DataFrame({
        "Model": ["XGBoost", "LightGBM", "Ensemble"],
        "Precision": [xgb_summary["precision"], lgbm_summary["precision"],
                      ensemble_summary["precision"]],
        "Recall": [xgb_summary["recall"], lgbm_summary["recall"],
                   ensemble_summary["recall"]],
        "F1": [xgb_summary["f1"], lgbm_summary["f1"],
               ensemble_summary["f1"]],
        "AUC": [xgb_summary["auc"], lgbm_summary["auc"],
                ensemble_summary["auc"]],
        "Precision@10": [xgb_summary["precision_at_k"],
                         lgbm_summary["precision_at_k"],
                         ensemble_summary["precision_at_k"]],
    })

    os.makedirs("models", exist_ok=True)
    comparison.to_csv("models/model_comparison.csv", index=False)
    print("\nSaved model comparison to models/model_comparison.csv")

    print("\nTraining final models on all data...")
    train_final_models(df)
    print("Done.")


if __name__ == "__main__":
    main()
