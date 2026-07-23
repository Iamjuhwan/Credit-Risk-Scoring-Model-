"""
Train and register the champion (v1) and a challenger (v2) model.

Run:
    python src/train.py

This mirrors your existing Credit-Risk-Scoring-Model workflow (XGBoost +
SHAP on Home Credit-style data), but adds MLflow-backed versioning so
every run is tracked with metrics, features, and a SHAP baseline that
Phase 3's drift monitor will compare live data against.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

from src.data_prep import FEATURE_COLUMNS, TARGET_COLUMN, load_data
from src.registry import ModelRegistry

ALL_FEATURES = FEATURE_COLUMNS + ["MonthlyIncome_missing"]


def train_one_model(X_train, y_train, X_test, y_test, params: dict) -> tuple[xgb.XGBClassifier, dict]:
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_pred_proba)),
        "pr_auc": float(average_precision_score(y_test, y_pred_proba)),
        "positive_rate_train": float(y_train.mean()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return model, metrics


def main():
    print("Loading data...")
    df = load_data()
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    registry = ModelRegistry()

    # --- Champion: v1 config, close to what you likely used originally ---
    champion_params = {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }
    print("Training champion (v1)...")
    champion_model, champion_metrics = train_one_model(X_train, y_train, X_test, y_test, champion_params)
    print(f"  Champion ROC-AUC: {champion_metrics['roc_auc']:.4f}")

    shap_baseline = registry.compute_shap_baseline(champion_model, X_train)
    score_percentiles = registry.compute_score_percentiles(champion_model, X_train)

    champion_run_id = registry.register_model(
        model=champion_model,
        model_name="credit_risk_xgb",
        metrics=champion_metrics,
        feature_names=ALL_FEATURES,
        shap_baseline=shap_baseline,
        score_percentiles=score_percentiles,
        params=champion_params,
        role="champion",
    )
    print(f"  Registered champion: {champion_run_id}")

    # --- Challenger: v2, a deliberately different config (Phase 4 A/B) ---
    challenger_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.9,
        "colsample_bytree": 0.7,
        "random_state": 7,
    }
    print("Training challenger (v2)...")
    challenger_model, challenger_metrics = train_one_model(X_train, y_train, X_test, y_test, challenger_params)
    print(f"  Challenger ROC-AUC: {challenger_metrics['roc_auc']:.4f}")

    challenger_shap = registry.compute_shap_baseline(challenger_model, X_train)
    challenger_percentiles = registry.compute_score_percentiles(challenger_model, X_train)

    challenger_run_id = registry.register_model(
        model=challenger_model,
        model_name="credit_risk_xgb",
        metrics=challenger_metrics,
        feature_names=ALL_FEATURES,
        shap_baseline=challenger_shap,
        score_percentiles=challenger_percentiles,
        params=challenger_params,
        role="challenger",
    )
    print(f"  Registered challenger: {challenger_run_id}")

    print("\nDone. Champion is loaded by the API at startup via champion_pointer.json.")
    print("Run `python src/serve.py` next to start the scoring API.")


if __name__ == "__main__":
    main()