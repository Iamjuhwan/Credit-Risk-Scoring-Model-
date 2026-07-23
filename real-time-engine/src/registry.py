"""
Model Registry for the Credit Risk & Fraud Engine.

Wraps MLflow's local tracking store so every trained model is versioned with:
- performance metrics (ROC-AUC, PR-AUC, KS statistic)
- feature list used at training time
- SHAP baseline (mean |SHAP| per feature) for later drift comparison
- champion/challenger status

Why MLflow (local file backend) instead of a hand-rolled JSON registry:
it's a real tool used in production MLOps stacks, and naming it on a CV/
in an interview carries more weight than "I saved metadata to a JSON file."
No external tracking server is required — everything runs against a local
`mlruns/` directory, so this works fully offline.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

REGISTRY_DIR = Path(__file__).resolve().parent.parent / "models"
MLRUNS_DIR = Path(__file__).resolve().parent.parent / "mlruns"
EXPERIMENT_NAME = "credit-risk-scoring"


class ModelRegistry:
    """Thin, opinionated wrapper around MLflow for this project's needs."""

    def __init__(self):
        MLRUNS_DIR.mkdir(exist_ok=True)
        REGISTRY_DIR.mkdir(exist_ok=True)
        # SQLite backend (not the legacy filesystem store) — this is the
        # backend MLflow itself now recommends, and it's what a real
        # deployment would use (swap for Postgres in production).
        db_path = MLRUNS_DIR / "mlflow.db"
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        mlflow.set_experiment(EXPERIMENT_NAME)
        self.client = MlflowClient()

    def register_model(
        self,
        model,
        model_name: str,
        metrics: dict[str, float],
        feature_names: list[str],
        shap_baseline: dict[str, float],
        score_percentiles: dict[str, float],
        params: dict[str, Any] | None = None,
        role: str = "challenger",
    ) -> str:
        """
        Log a trained model + its metadata as a new MLflow run, and mirror
        the key metadata to a flat JSON file in models/ for quick reads
        from the FastAPI service (avoids an MLflow query on every startup).

        role: "champion" or "challenger" — used by the scoring API to decide
        traffic split in Phase 4.
        """
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_params(params or {})
            mlflow.log_metrics(metrics)
            mlflow.xgboost.log_model(model, artifact_path="model")

            run_id = run.info.run_id
            timestamp = datetime.now(timezone.utc).isoformat()

            metadata = {
                "run_id": run_id,
                "model_name": model_name,
                "role": role,
                "registered_at": timestamp,
                "metrics": metrics,
                "feature_names": feature_names,
                "shap_baseline": shap_baseline,
                "score_percentiles": score_percentiles,
            }

            metadata_path = REGISTRY_DIR / f"{model_name}_{run_id[:8]}.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            # Always keep a pointer to whichever model is current champion,
            # so the API can load it with one read, not a directory scan.
            if role == "champion":
                pointer_path = REGISTRY_DIR / "champion_pointer.json"
                with open(pointer_path, "w") as f:
                    json.dump({"run_id": run_id, "metadata_path": str(metadata_path)}, f, indent=2)

        return run_id

    def load_champion(self) -> tuple[Any, dict]:
        """Load the current champion model + its metadata."""
        pointer_path = REGISTRY_DIR / "champion_pointer.json"
        if not pointer_path.exists():
            raise FileNotFoundError(
                "No champion model registered yet. Run train.py first."
            )
        with open(pointer_path) as f:
            pointer = json.load(f)

        model_uri = f"runs:/{pointer['run_id']}/model"
        model = mlflow.xgboost.load_model(model_uri)

        with open(pointer["metadata_path"]) as f:
            metadata = json.load(f)

        return model, metadata

    def list_versions(self) -> list[dict]:
        """List every registered model's metadata (for the dashboard)."""
        versions = []
        for f in sorted(REGISTRY_DIR.glob("*.json")):
            if f.name == "champion_pointer.json":
                continue
            with open(f) as fh:
                versions.append(json.load(fh))
        return versions

    def compute_shap_baseline(self, model, X: pd.DataFrame, sample_size: int = 500) -> dict[str, float]:
        """
        Compute mean |SHAP value| per feature on a sample of training data.
        This becomes the reference distribution that live scoring data gets
        compared against in Phase 3 (drift detection).
        """
        import shap

        sample = X.sample(min(sample_size, len(X)), random_state=42)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        return dict(zip(X.columns.tolist(), mean_abs_shap.tolist()))

    def compute_score_percentiles(self, model, X: pd.DataFrame) -> dict[str, float]:
        """
        Compute the predicted-probability distribution on training data.

        Why this matters: XGBoost trained with `scale_pos_weight` to handle
        class imbalance no longer outputs well-calibrated probabilities —
        the *ranking* is still valid (hence ROC-AUC is a fair metric), but
        a raw score of e.g. 0.33 does NOT mean "33% true default chance."
        On this dataset the true default rate is ~6.7%, but the model's
        median predicted score is ~0.21.

        Fixed thresholds like "low < 0.05, high > 0.20" are therefore
        meaningless. Instead, risk bands should be defined relative to the
        model's own score distribution on training data (e.g. "high" =
        top 10% of scores this model produces). These percentiles are
        stored in the registry and read by the scoring API at runtime.
        """
        probs = model.predict_proba(X)[:, 1]
        return {
            "p50": float(np.quantile(probs, 0.50)),
            "p70": float(np.quantile(probs, 0.70)),
            "p90": float(np.quantile(probs, 0.90)),
            "p95": float(np.quantile(probs, 0.95)),
        }