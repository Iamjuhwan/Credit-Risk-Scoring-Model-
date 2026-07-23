# Credit-Risk-Scoring-Model-# Credit Risk Scoring Model
### Predicting Loan Default Probability with XGBoost, SHAP Explainability & Banking-Standard Metrics

---

## The Business Problem

Banks lose billions annually to loan defaults. Manual credit assessments are slow, inconsistent, and often miss subtle risk signals buried across an applicant's financial history. This project builds an **automated credit scorecard** that ranks applicants by default probability — enabling loan officers to make faster, fairer, and more defensible lending decisions.

The model answers one question: **given an applicant's financial profile, how likely are they to default on their loan?**

---

## Results

| Model | ROC-AUC | Gini Coefficient | KS Statistic |
|-------|---------|-----------------|--------------|
| Logistic Regression (baseline) | 0.636 | 0.272 | 0.204 |
| Random Forest | 0.753 | 0.507 | 0.379 |
| **XGBoost (final model)** | **0.780** | **0.561** | **0.425** |

**14.45% improvement in ROC-AUC over the logistic regression baseline.**

> **Industry benchmarks:** KS Statistic > 0.40 = strong scorecard. Gini > 0.50 = strong discriminatory power. This model exceeds both thresholds.

---

## What These Metrics Mean in Practice

- **ROC-AUC of 0.780** — the model correctly ranks a defaulting applicant above a non-defaulting one 78% of the time
- **KS Statistic of 0.425** — the model achieves maximum separation between the default and non-default score distributions at the 42.5th percentile, giving credit officers a clear threshold for loan approval decisions
- **Gini of 0.561** — the model's scorecard has strong discriminatory power, comparable to commercial bureau scores used by banks

---

## Dataset

**Home Credit Default Risk** — [Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk)

| File | Description | Size |
|------|-------------|------|
| `application_train/test.csv` | Main applicant data | 307,511 applicants |
| `bureau.csv` | Credit bureau history | External credit records |
| `bureau_balance.csv` | Monthly bureau balances | Payment status history |
| `previous_application.csv` | Previous loan applications | Historical decisions |
| `installments_payments.csv` | Repayment history | Payment behaviour |

**Train set:** 246,008 applicants | **Validation set:** 61,503 applicants | **Features:** 160 (including 15 engineered)

---

## Feature Engineering

15 domain-informed financial features were engineered — each with a direct credit risk interpretation:

| Feature | Formula | Credit Risk Interpretation |
|---------|---------|---------------------------|
| `DEBT_TO_INCOME_RATIO` | AMT_CREDIT / AMT_INCOME | Higher = more debt relative to income = higher risk |
| `ANNUITY_TO_INCOME_RATIO` | AMT_ANNUITY / AMT_INCOME | Fraction of income consumed by repayments |
| `CREDIT_TO_GOODS_RATIO` | AMT_CREDIT / AMT_GOODS_PRICE | How much extra the borrower takes beyond goods value |
| `DAYS_EMPLOYED_FRAC` | DAYS_EMPLOYED / DAYS_BIRTH | Employment stability relative to age |
| `INCOME_PER_PERSON` | AMT_INCOME / CNT_FAM_MEMBERS | Income per dependent |
| `EMPLOYMENT_ANOMALY` | DAYS_EMPLOYED == 365243 | Known anomaly — strong default predictor |
| `EXT_SOURCE_MEAN` | Mean of EXT_SOURCE_1/2/3 | Aggregate external bureau risk score |
| `BUREAU_DELINQUENCY_RATE` | Overdue months / Total months | Historical payment failure rate |
| `PREV_APPROVAL_RATE` | Approved / Total applications | Track record with previous lenders |

---

## SHAP Explainability

Banks must justify credit decisions to regulators. Every prediction in this model is explainable using SHAP (SHapley Additive exPlanations).

**Global feature importance** — which factors drive default predictions most across all applicants:

![SHAP Summary Plot](shap_summary.png)

**Individual decision explanation** — why a specific applicant was scored the way they were:

```
=== Credit Decision Report — Applicant #1042 ===
Default Probability : 67.3%
Risk Category       : HIGH

Top 5 Risk INCREASING Factors:
  + EXT_SOURCE_MEAN            | SHAP: +0.4821  (low bureau score)
  + DEBT_TO_INCOME_RATIO       | SHAP: +0.3104  (high debt load)
  + EMPLOYMENT_ANOMALY         | SHAP: +0.2876  (employment gap detected)
  + BUREAU_DELINQUENCY_RATE    | SHAP: +0.1943  (past payment failures)
  + ANNUITY_TO_INCOME_RATIO    | SHAP: +0.1205  (repayments strain income)

Top 5 Risk DECREASING Factors:
  + AGE_YEARS                  | SHAP: -0.0987  (older applicant, more stable)
  + PREV_APPROVAL_RATE         | SHAP: -0.0654  (previously approved elsewhere)
```

This output is suitable for regulatory reporting and customer communications under CBN guidelines.

---

## Credit Score Output

Model probabilities are converted to a **300–850 credit score scale** using PDO (Points to Double Odds) transformation — the same format used by commercial credit bureaus:

```python
# Low default probability → High credit score
prob = 0.05  →  score ≈ 780  (LOW risk — approve)
prob = 0.25  →  score ≈ 620  (MEDIUM risk — review)
prob = 0.60  →  score ≈ 480  (HIGH risk — decline)
```

---

## Project Structure

```
credit-risk-scoring/
│
├── credit_risk_scoring.ipynb   # Full pipeline notebook
├── README.md                   # This file
│
├── outputs/
│   ├── credit_risk_xgb_model.pkl   # Saved XGBoost model
│   ├── submission.csv               # Kaggle leaderboard submission
│   ├── shap_summary.png             # Global SHAP feature importance
│   ├── model_comparison.png         # ROC & Precision-Recall curves
│   ├── scorecard_analysis.png       # Score distribution + KS plot
│   └── eda_overview.png             # Class distribution & missing values
```


### Dependencies
```bash
pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn fastapi
```

---

## Pipeline Overview

```
Raw Data (6 tables)
        │
        ▼
Data Engineering ──── SQL-style joins across bureau, previous apps, installments
        │
        ▼
Feature Engineering ── 15 domain-informed financial features
        │
        ▼
Modelling ─────────── Logistic Regression → Random Forest → XGBoost
        │
        ▼
Evaluation ────────── ROC-AUC, Gini Coefficient, KS Statistic, Precision-Recall
        │
        ▼
Explainability ─────── SHAP summary + waterfall plots per applicant
        │
        ▼
Scoring ───────────── 300-850 credit score via PDO transformation
        │
        ▼
Deployment ────────── FastAPI microservice (real-time scoring endpoint)
```

---

## Regulatory Alignment

This project is designed with Nigerian banking regulation in mind:

- **CBN Guidelines** — SHAP explanations make individual credit decisions auditable and justifiable to regulators
- **Basel III** — model documentation, performance benchmarking, and validation set evaluation follow risk model governance principles
- **Fairness** — `class_weight='balanced'` and `scale_pos_weight` ensure the model does not systematically ignore minority-class (default) applicants due to class imbalance




# Phase 2: Real-Time Scoring API ✅

## What's in Phase 2

- `src/serve.py` — FastAPI service with `/score` and `/health` endpoints.
  Loads the champion model once at startup, attaches a SHAP explanation
  (top 5 contributing features) to every prediction, and logs every
  request to `logs/scoring_log.jsonl` — this log becomes Phase 3's drift
  monitoring data source.
- `tests/load_test.py` — Locust load test script.
- `Dockerfile` — containerizes the service for deployment.

## A calibration bug worth knowing about (and worth mentioning in interviews)

The champion model is trained with `scale_pos_weight` to handle class
imbalance (~6.7% positive rate). This preserves ranking quality (ROC-AUC
stays valid) but **badly distorts the raw predicted probabilities** — the
model's median score is ~0.21 even though the true default rate is
~6.7%. A naive fixed threshold like "high risk if score > 0.20" would
misclassify roughly half of all applicants as high risk.

Fix: `ModelRegistry.compute_score_percentiles()` computes the model's own
score distribution on training data (p50/p70/p90/p95) at training time
and stores it in the registry metadata. `serve.py`'s `_risk_band()`
function uses these percentiles instead of fixed cutoffs — "high risk"
means top 10% of scores _this model_ produces, not an absolute
probability. Verified against two test applicants: a clean profile
(no late payments) now correctly scores "low," and a genuinely risky
profile (multiple delinquencies, high utilization) correctly scores
"high."

## Quickstart

```bash
uvicorn src.serve:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger docs.

Test it:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "RevolvingUtilizationOfUnsecuredLines": 0.45,
    "age": 38,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.32,
    "MonthlyIncome": 4500,
    "NumberOfOpenCreditLinesAndLoans": 6,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2
  }'
```

## Load test results

50 concurrent users, 20 seconds, 1392 `/score` requests, **0 failures**:

| Percentile | Latency |
| ---------- | ------- |
| p50        | 23ms    |
| p95        | 78ms    |
| p99        | 100ms   |
| max        | 130ms   |

Comfortably under the 200ms target even at the tail. Reproduce with:

```bash
locust -f tests/load_test.py --host http://localhost:8000 \
  --headless -u 50 -r 10 -t 20s --csv=tests/load_results
```

## Docker

```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

## Deploying (Render / Fly.io free tier)

1. Push this repo to GitHub (already done if you're reading this from there)
2. On [Render](https://render.com): New → Web Service → connect repo →
   choose "Docker" as the environment → deploy. Render auto-detects the
   `Dockerfile`.
3. On [Fly.io](https://fly.io): `fly launch` from inside the project
   directory, it'll detect the Dockerfile and prompt you through the rest.
4. Either way, you'll get a public URL — put it in your case study and
   your CV.

## Next: Phase 3

Build the drift monitor using `evidently`, comparing live scoring data
(logged in `logs/scoring_log.jsonl`) against the training-time SHAP
baseline and feature distributions stored in the registry.
