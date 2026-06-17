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

---

## How to Run

### On Kaggle (recommended — data pre-mounted)
1. Go to the [competition page](https://www.kaggle.com/competitions/home-credit-default-risk)
2. Click **New Notebook** — data is automatically available
3. Upload `credit_risk_scoring.ipynb` and run all cells

### On Google Colab
1. Get your Kaggle API token from [kaggle.com/settings](https://www.kaggle.com/settings) → API → Create New Token
2. In Colab, click the 🔑 **Secrets** icon (left sidebar) → Add new secret:
   - Name: `KAGGLE_TOKEN`
   - Value: your token
   - Toggle Notebook access: ON
3. Accept competition rules at [this link](https://www.kaggle.com/competitions/home-credit-default-risk/rules)
4. Run **Cell 0** — it downloads and unzips the data automatically
5. Run all remaining cells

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

---

## Author

**Jesujuwon Egbewale**  
Data Scientist | Applied ML Researcher  
[LinkedIn](#) • [GitHub](#) • [HuggingFace](#)

*Student Researcher at ParazimAI | ML Collective Research Member | AfricaNLP 2026*
