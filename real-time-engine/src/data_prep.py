"""
Data loading :

- MonthlyIncome: ~19,700 missing values (~20%)
- NumberOfDependents: ~3,900 missing values (~2.6%)
- DebtRatio and RevolvingUtilizationOfUnsecuredLines contain extreme
  outliers (some >10,000x normal range) that are almost certainly data
  entry errors, not real signal
- Target is imbalanced: ~6.7% positive class
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DATA_PATH = DATA_DIR / "cs-training.csv"

RAW_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]
TARGET_COLUMN = "SeriousDlqin2yrs"

# Engineered features added on top of the raw columns — this is the kind
# of feature engineering worth narrating in your case study / SHAP writeup.
ENGINEERED_COLUMNS = [
    "TotalPastDue",
    "IncomePerDependent",
    "CreditLinesPerAge",
    "HasRealEstate",
    "UtilizationExtreme",
]

FEATURE_COLUMNS = RAW_COLUMNS + ENGINEERED_COLUMNS


def _clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Missing value handling ---
    # MonthlyIncome: median imputation is defensible here since income is
    # right-skewed. Flag before imputing so the model can still use
    # "was this missing" as a signal if useful.
    df["MonthlyIncome_missing"] = df["MonthlyIncome"].isna().astype(int)
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)

    # --- Outlier handling ---
    # RevolvingUtilizationOfUnsecuredLines should be a ratio (~0-1 range for
    # sane values) but the raw data has values up to ~50,000 due to entry
    # errors. Cap at the 99.5th percentile rather than dropping rows, to
    # avoid throwing away otherwise-valid applicant records.
    util_cap = df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.995)
    df["UtilizationExtreme"] = (df["RevolvingUtilizationOfUnsecuredLines"] > util_cap).astype(int)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=util_cap)

    debt_ratio_cap = df["DebtRatio"].quantile(0.995)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=debt_ratio_cap)

    # age=0 exists in raw data (clearly invalid) — replace with median.
    df.loc[df["age"] < 18, "age"] = df["age"].median()

    # --- Feature engineering ---
    df["TotalPastDue"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"]
        + df["NumberOfTimes90DaysLate"]
        + df["NumberOfTime60-89DaysPastDueNotWorse"]
    )
    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    df["CreditLinesPerAge"] = df["NumberOfOpenCreditLinesAndLoans"] / df["age"]
    df["HasRealEstate"] = (df["NumberRealEstateLoansOrLines"] > 0).astype(int)

    return df


def load_data() -> pd.DataFrame:
    """Load and clean the real Give Me Some Credit dataset."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected dataset at {RAW_DATA_PATH}. "
            "Download cs-training.csv from the Give Me Some Credit dataset "
            "(Kaggle) and place it in data/."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    df = _clean_and_engineer(df)

    keep_cols = FEATURE_COLUMNS + ["MonthlyIncome_missing", TARGET_COLUMN]
    return df[keep_cols]
