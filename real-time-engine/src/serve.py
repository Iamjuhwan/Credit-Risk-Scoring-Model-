"""
Real-time credit risk scoring API.

Loads the current champion model from the registry at startup and serves
predictions with per-request SHAP explanations attached. Every request is
logged to disk (logs/scoring_log.jsonl) — this becomes the data source for
Phase 3's drift monitor, which compares the live-traffic feature
distribution against the training-time SHAP baseline stored in the
registry metadata.

Run:
    uvicorn src.serve:app --reload --port 8000

Docs (auto-generated):
    http://localhost:8000/docs
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.registry import ModelRegistry

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / "scoring_log.jsonl"

app = FastAPI(
    title="Credit Risk Scoring API",
    description="Real-time credit risk scoring with SHAP explainability.",
    version="1.0.0",
)

# --- Loaded once at startup, reused across requests ---
_state: dict = {}


@app.on_event("startup")
def load_model():
    registry = ModelRegistry()
    model, metadata = registry.load_champion()
    _state["model"] = model
    _state["metadata"] = metadata
    _state["explainer"] = shap.TreeExplainer(model)
    _state["feature_names"] = metadata["feature_names"]
    print(f"[serve] Loaded champion model {metadata['run_id'][:8]} "
          f"(ROC-AUC={metadata['metrics']['roc_auc']:.4f})")


# --- Request schema ---
# Field aliases match the raw dataset's column names exactly (some contain
# hyphens, which aren't valid Python identifiers), while the Python-side
# attribute names stay clean/importable.
class ApplicantInput(BaseModel):
    revolving_utilization: float = Field(..., alias="RevolvingUtilizationOfUnsecuredLines", ge=0)
    age: int = Field(..., ge=18, le=110)
    times_30_59_days_late: int = Field(..., alias="NumberOfTime30-59DaysPastDueNotWorse", ge=0)
    debt_ratio: float = Field(..., alias="DebtRatio", ge=0)
    monthly_income: float | None = Field(None, alias="MonthlyIncome", ge=0)
    open_credit_lines: int = Field(..., alias="NumberOfOpenCreditLinesAndLoans", ge=0)
    times_90_days_late: int = Field(..., alias="NumberOfTimes90DaysLate", ge=0)
    real_estate_loans: int = Field(..., alias="NumberRealEstateLoansOrLines", ge=0)
    times_60_89_days_late: int = Field(..., alias="NumberOfTime60-89DaysPastDueNotWorse", ge=0)
    dependents: int = Field(0, alias="NumberOfDependents", ge=0)

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "RevolvingUtilizationOfUnsecuredLines": 0.45,
                "age": 38,
                "NumberOfTime30-59DaysPastDueNotWorse": 0,
                "DebtRatio": 0.32,
                "MonthlyIncome": 4500,
                "NumberOfOpenCreditLinesAndLoans": 6,
                "NumberOfTimes90DaysLate": 0,
                "NumberRealEstateLoansOrLines": 1,
                "NumberOfTime60-89DaysPastDueNotWorse": 0,
                "NumberOfDependents": 2,
            }
        }


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_contribution: float


class ScoreResponse(BaseModel):
    risk_score: float
    risk_band: str
    top_factors: list[FeatureContribution]
    model_run_id: str
    model_role: str
    latency_ms: float


def _engineer_features(payload: ApplicantInput) -> pd.DataFrame:
    """Mirror the exact feature engineering used in src/data_prep.py so
    live requests are transformed identically to training data."""
    income = payload.monthly_income
    income_missing = int(income is None)
    income_value = income if income is not None else 5400.0  # training median fallback

    row = {
        "RevolvingUtilizationOfUnsecuredLines": payload.revolving_utilization,
        "age": payload.age,
        "NumberOfTime30-59DaysPastDueNotWorse": payload.times_30_59_days_late,
        "DebtRatio": payload.debt_ratio,
        "MonthlyIncome": income_value,
        "NumberOfOpenCreditLinesAndLoans": payload.open_credit_lines,
        "NumberOfTimes90DaysLate": payload.times_90_days_late,
        "NumberRealEstateLoansOrLines": payload.real_estate_loans,
        "NumberOfTime60-89DaysPastDueNotWorse": payload.times_60_89_days_late,
        "NumberOfDependents": payload.dependents,
        "MonthlyIncome_missing": income_missing,
    }
    row["TotalPastDue"] = (
        row["NumberOfTime30-59DaysPastDueNotWorse"]
        + row["NumberOfTimes90DaysLate"]
        + row["NumberOfTime60-89DaysPastDueNotWorse"]
    )
    row["IncomePerDependent"] = row["MonthlyIncome"] / (row["NumberOfDependents"] + 1)
    row["CreditLinesPerAge"] = row["NumberOfOpenCreditLinesAndLoans"] / row["age"]
    row["HasRealEstate"] = int(row["NumberRealEstateLoansOrLines"] > 0)
    # UtilizationExtreme requires the training-time cap threshold; treat
    # anything above the 99.5th percentile seen in training (~1.0-2.0 range
    # for this dataset) as extreme. Loaded from metadata if available,
    # else a safe static fallback.
    util_cap = _state.get("metadata", {}).get("utilization_cap", 1.4)
    row["UtilizationExtreme"] = int(row["RevolvingUtilizationOfUnsecuredLines"] > util_cap)

    feature_names = _state["feature_names"]
    return pd.DataFrame([row])[feature_names]


def _risk_band(score: float) -> str:
    """
    Risk bands are defined relative to THIS model's own score distribution
    on training data, not fixed probability cutoffs. This matters because
    `scale_pos_weight` (used to handle class imbalance) makes XGBoost's
    predicted probabilities uncalibrated — ranking is preserved (so
    ROC-AUC is valid) but raw scores run much higher than true default
    likelihood. On this dataset the true default rate is ~6.7%, but the
    model's median predicted score is ~0.21. Percentile thresholds are
    computed at training time (see registry.compute_score_percentiles)
    and loaded from the champion's metadata at startup.
    """
    percentiles = _state["metadata"]["score_percentiles"]
    if score < percentiles["p70"]:
        return "low"
    elif score < percentiles["p90"]:
        return "medium"
    return "high"


def _log_request(input_row: pd.DataFrame, score: float, latency_ms: float):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": input_row.iloc[0].to_dict(),
        "risk_score": score,
        "latency_ms": latency_ms,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


@app.get("/health")
def health():
    if "metadata" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_run_id": _state["metadata"]["run_id"],
        "model_role": _state["metadata"]["role"],
        "roc_auc": _state["metadata"]["metrics"]["roc_auc"],
        "registered_at": _state["metadata"]["registered_at"],
    }


@app.post("/score", response_model=ScoreResponse)
def score(payload: ApplicantInput):
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()

    X = _engineer_features(payload)
    model = _state["model"]
    explainer = _state["explainer"]

    proba = float(model.predict_proba(X)[0, 1])
    shap_values = explainer.shap_values(X)[0]

    contributions = sorted(
        zip(_state["feature_names"], X.iloc[0].tolist(), shap_values.tolist()),
        key=lambda t: abs(t[2]),
        reverse=True,
    )[:5]

    top_factors = [
        FeatureContribution(feature=f, value=v, shap_contribution=s)
        for f, v, s in contributions
    ]

    latency_ms = (time.perf_counter() - start) * 1000
    _log_request(X, proba, latency_ms)

    return ScoreResponse(
        risk_score=round(proba, 4),
        risk_band=_risk_band(proba),
        top_factors=top_factors,
        model_run_id=_state["metadata"]["run_id"],
        model_role=_state["metadata"]["role"],
        latency_ms=round(latency_ms, 2),
    )
