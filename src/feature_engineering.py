"""
Stable financial feature engineering module.

This module must contain engineer_features because
loan_prediction.py imports it from here.
"""

import numpy as np
import pandas as pd


NUMERIC_FEATURES = [
    "monthly_income",
    "loan_amount",
    "credit_score",
    "previous_defaults",
    "existing_monthly_emi",
    "employment_tenure_years",
    "interest_rate",
    "loan_tenure_months",
    "average_bank_balance",
]


def engineer_features(data):
    """
    Generate financial ratios and derived features
    from the original nine loan application features.
    """

    if isinstance(data, np.ndarray):
        data = pd.DataFrame(
            data,
            columns=NUMERIC_FEATURES,
        )

    elif not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(
            data,
            columns=NUMERIC_FEATURES,
        )

    data = data.copy()

    monthly_income = data["monthly_income"].clip(lower=0)
    loan_amount = data["loan_amount"].clip(lower=0)
    existing_emi = data["existing_monthly_emi"].clip(lower=0)
    bank_balance = data["average_bank_balance"].clip(lower=0)

    annual_income = monthly_income * 12

    data["debt_to_income_ratio"] = (
        existing_emi
        / monthly_income.replace(0, np.nan)
    )

    data["loan_to_annual_income_ratio"] = (
        loan_amount
        / annual_income.replace(0, np.nan)
    )

    data["balance_to_income_ratio"] = (
        bank_balance
        / monthly_income.replace(0, np.nan)
    )

    annual_rate = data["interest_rate"].clip(lower=0) / 100
    monthly_rate = annual_rate / 12

    tenure = data["loan_tenure_months"].clip(lower=1)

    denominator = -np.expm1(
        -tenure * np.log1p(monthly_rate)
    )

    estimated_emi = np.divide(
        loan_amount * monthly_rate,
        denominator,
        out=np.zeros(len(data), dtype=float),
        where=denominator > 0,
    )

    estimated_emi = np.where(
        monthly_rate == 0,
        loan_amount / tenure,
        estimated_emi,
    )

    data["estimated_monthly_emi"] = estimated_emi

    data["total_emi_to_income_ratio"] = (
        (existing_emi + estimated_emi)
        / monthly_income.replace(0, np.nan)
    )

    data["log_monthly_income"] = np.log1p(monthly_income)
    data["log_loan_amount"] = np.log1p(loan_amount)
    data["log_bank_balance"] = np.log1p(bank_balance)

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True,
    )

    return data