
"""
Explainable AI and Model Governance Framework
==============================================

Project:
    Banking Loan Default Prediction and Intelligent Risk Assessment

Purpose:
    Provide global and local model-behaviour explanations,
    financial feature analysis, model evaluation, calibration
    diagnostics, risk-threshold analysis and governance reporting.

Compatible with:
    src/loan_prediction.py
    app.py

Model:
    Calibrated scikit-learn Pipeline

Original input features:
    1. monthly_income
    2. loan_amount
    3. credit_score
    4. previous_defaults
    5. existing_monthly_emi
    6. employment_tenure_years
    7. interest_rate
    8. loan_tenure_months
    9. average_bank_balance

Target:
    default = 0: No observed default
    default = 1: Observed default

Important:
    These explanations describe model behaviour. They do not
    establish causal relationships or guarantee lending outcomes.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = MODEL_DIR / "loan_model.pkl"

EVALUATION_PATH = MODEL_DIR / "model_evaluation.json"

IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"

COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"

TRAINING_DATA_PATH = DATA_DIR / "loan_training_data.csv"

XAI_REPORT_PATH = REPORT_DIR / "explainability_report.json"

XAI_IMPORTANCE_PATH = REPORT_DIR / "xai_feature_importance.csv"

RANDOM_STATE = 42

DEFAULT_THRESHOLD = 0.50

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

TARGET = "default"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. MODEL LOADING
# ============================================================

def load_explainability_model():
    """
    Load the calibrated model using the official loan
    prediction module.

    This ensures compatibility with the model package
    saved by loan_prediction.py.
    """

    try:
        from src.loan_prediction import load_loan_model

        return load_loan_model()

    except Exception as exc:
        raise RuntimeError(
            "Unable to load the loan prediction model. "
            "Ensure that models/loan_model.pkl exists and "
            "the latest loan_prediction.py has been used."
        ) from exc


# ============================================================
# 3. DATA VALIDATION
# ============================================================

def validate_explainability_data(data, require_target=False):
    """
    Validate the original nine input features.

    Target is required for supervised evaluation and
    permutation importance.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    required_columns = NUMERIC_FEATURES.copy()

    if require_target:
        required_columns.append(TARGET)

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    validated = data[required_columns].copy()

    for column in required_columns:
        validated[column] = pd.to_numeric(
            validated[column],
            errors="coerce",
        )

    if validated[NUMERIC_FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "Some records contain no usable feature values."
        )

    if require_target:

        if validated[TARGET].isna().any():
            raise ValueError(
                "Target column contains missing values."
            )

        if not set(validated[TARGET].unique()).issubset({0, 1}):
            raise ValueError(
                "Target must contain only 0 and 1."
            )

        if validated[TARGET].nunique() != 2:
            raise ValueError(
                "Evaluation requires both target classes."
            )

        validated[TARGET] = validated[TARGET].astype(int)

    return validated


# ============================================================
# 4. GLOBAL FEATURE IMPORTANCE
# ============================================================

def get_feature_importance():
    """
    Load permutation importance generated during training.

    The latest loan_prediction.py stores:
        feature
        importance_mean
        importance_std

    Returns the same field names expected by app.py.
    """

    if not IMPORTANCE_PATH.exists():

        raise FileNotFoundError(
            "Feature importance file not found. "
            "Train the model first using "
            "python -m src.loan_prediction"
        )

    importance = pd.read_csv(IMPORTANCE_PATH)

    required = [
        "feature",
        "importance_mean",
        "importance_std",
    ]

    missing = [
        column for column in required
        if column not in importance.columns
    ]

    if missing:
        raise ValueError(
            f"Invalid feature importance file. Missing: {missing}"
        )

    importance = importance[required].copy()

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance["rank"] = np.arange(
        1,
        len(importance) + 1,
    )

    return importance


def calculate_permutation_importance(
    evaluation_data,
    model=None,
    n_repeats=20,
):
    """
    Calculate global model-independent permutation importance.

    IMPORTANT:
        evaluation_data should be a separate, representative,
        labelled evaluation dataset.

    Do not use the training dataset and describe the results
    as independent test-set explanations.
    """

    data = validate_explainability_data(
        evaluation_data,
        require_target=True,
    )

    X = data[NUMERIC_FEATURES]
    y = data[TARGET]

    if model is None:
        model = load_explainability_model()

    if y.nunique() != 2:
        raise ValueError(
            "Both target classes are required."
        )

    result = permutation_importance(
        estimator=model,
        X=X,
        y=y,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance = pd.DataFrame(
        {
            "feature": NUMERIC_FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )

    importance.sort_values(
        "importance_mean",
        ascending=False,
        inplace=True,
    )

    importance.reset_index(drop=True, inplace=True)

    importance["rank"] = np.arange(
        1,
        len(importance) + 1,
    )

    importance["interpretation"] = importance[
        "importance_mean"
    ].apply(
        lambda value: (
            "Positive model reliance"
            if value > 0
            else "No positive measured contribution"
        )
    )

    XAI_IMPORTANCE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    importance.to_csv(
        XAI_IMPORTANCE_PATH,
        index=False,
    )

    return importance


# ============================================================
# 5. FINANCIAL FEATURE ENGINEERING FOR EXPLANATION
# ============================================================

def calculate_financial_indicators(input_data):
    """
    Calculate transparent financial indicators for an application.

    These indicators describe financial relationships.
    They are not automatically equivalent to the model's
    learned feature contributions.
    """

    if isinstance(input_data, dict):
        data = pd.DataFrame([input_data])

    elif isinstance(input_data, pd.DataFrame):
        data = input_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary or DataFrame."
        )

    data = validate_explainability_data(data)

    rows = []

    for _, row in data.iterrows():

        income = float(row["monthly_income"])
        loan = float(row["loan_amount"])
        existing_emi = float(row["existing_monthly_emi"])
        balance = float(row["average_bank_balance"])
        rate = float(row["interest_rate"])
        tenure = int(row["loan_tenure_months"])

        if income <= 0 or loan <= 0 or tenure <= 0:
            raise ValueError(
                "Income, loan amount and tenure must be positive."
            )

        monthly_rate = rate / 1200

        if monthly_rate > 0:

            estimated_emi = (
                loan
                * monthly_rate
                * (1 + monthly_rate) ** tenure
                / (
                    (1 + monthly_rate) ** tenure - 1
                )
            )

        else:

            estimated_emi = loan / tenure

        debt_to_income = existing_emi / income

        loan_to_annual_income = loan / (income * 12)

        balance_to_income = balance / income

        total_emi = existing_emi + estimated_emi

        total_emi_ratio = total_emi / income

        rows.append(
            {
                "monthly_income": income,
                "loan_amount": loan,
                "credit_score": float(row["credit_score"]),
                "previous_defaults": int(row["previous_defaults"]),
                "existing_monthly_emi": existing_emi,
                "employment_tenure_years": float(
                    row["employment_tenure_years"]
                ),
                "interest_rate": rate,
                "loan_tenure_months": tenure,
                "average_bank_balance": balance,
                "debt_to_income_ratio": debt_to_income,
                "loan_to_annual_income_ratio": loan_to_annual_income,
                "balance_to_income_ratio": balance_to_income,
                "estimated_monthly_emi": estimated_emi,
                "total_emi_to_income_ratio": total_emi_ratio,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 6. LOCAL APPLICATION EXPLANATION
# ============================================================

def explain_individual_application(
    application,
    model=None,
    reference_data=None,
):
    """
    Produce a local perturbation-based explanation.

    Method:
        1. Calculate the original application's probability.
        2. Replace one feature at a time with a reference value.
        3. Recalculate the model probability.
        4. Report the change in predicted probability.

    Reference values:
        Median values from reference_data, if supplied.
        Otherwise, the supplied application is used as the
        reference baseline, which produces no meaningful
        population comparison.

    This is a sensitivity analysis, not SHAP or a causal
    attribution method. Correlated features can affect results.
    """

    if isinstance(application, dict):
        application_df = pd.DataFrame([application])

    elif isinstance(application, pd.DataFrame):
        application_df = application.copy()

    else:
        raise TypeError(
            "Application must be a dictionary or DataFrame."
        )

    application_df = validate_explainability_data(
        application_df
    )

    if len(application_df) != 1:
        raise ValueError(
            "Local explanation accepts exactly one application."
        )

    if model is None:
        model = load_explainability_model()

    original_probability = float(
        model.predict_proba(application_df)[0, 1]
    )

    if reference_data is not None:

        reference = validate_explainability_data(
            reference_data
        )

        baseline = reference[NUMERIC_FEATURES].median()

    else:

        baseline = application_df.iloc[0].copy()

    results = []

    for feature in NUMERIC_FEATURES:

        perturbed = application_df.copy()

        perturbed.loc[:, feature] = baseline[feature]

        changed_probability = float(
            model.predict_proba(perturbed)[0, 1]
        )

        probability_change = (
            original_probability - changed_probability
        )

        results.append(
            {
                "feature": feature,
                "actual_value": float(
                    application_df.iloc[0][feature]
                ),
                "reference_value": float(
                    baseline[feature]
                ),
                "original_default_probability": (
                    original_probability
                ),
                "perturbed_default_probability": (
                    changed_probability
                ),
                "probability_change": probability_change,
                "absolute_probability_change": abs(
                    probability_change
                ),
            }
        )

    explanation = pd.DataFrame(results)

    explanation.sort_values(
        "absolute_probability_change",
        ascending=False,
        inplace=True,
    )

    explanation.reset_index(drop=True, inplace=True)

    explanation["rank"] = np.arange(
        1,
        len(explanation) + 1,
    )

    explanation["direction"] = explanation[
        "probability_change"
    ].apply(
        lambda value: (
            "Higher predicted risk relative to reference"
            if value > 0
            else (
                "Lower predicted risk relative to reference"
                if value < 0
                else "No measured change"
            )
        )
    )

    return {
        "original_default_probability": original_probability,
        "explanation_method": "One-feature-at-a-time perturbation",
        "reference_method": (
            "Evaluation dataset median"
            if reference_data is not None
            else "Application's own feature values"
        ),
        "feature_analysis": explanation,
        "interpretation_warning": (
            "This is a model sensitivity analysis. "
            "It is not a causal explanation or a SHAP attribution. "
            "Changing one feature at a time can create unrealistic "
            "combinations and does not account for feature dependence."
        ),
    }


# ============================================================
# 7. SUPERVISED MODEL EVALUATION
# ============================================================

def evaluate_model(
    evaluation_data,
    model=None,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Evaluate a calibrated model using labelled evaluation data.

    Prefer a separate holdout or out-of-time evaluation dataset.
    """

    if not 0 < threshold < 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    data = validate_explainability_data(
        evaluation_data,
        require_target=True,
    )

    X = data[NUMERIC_FEATURES]
    y = data[TARGET]

    if model is None:
        model = load_explainability_model()

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "evaluation_records": int(len(data)),
        "default_records": int(y.sum()),
        "non_default_records": int((y == 0).sum()),
        "decision_threshold": float(threshold),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        ),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=[0, 1],
        ).tolist(),
    }

    return metrics


# ============================================================
# 8. PROBABILITY CALIBRATION ANALYSIS
# ============================================================

def calculate_calibration_data(
    evaluation_data,
    model=None,
    n_bins=10,
):
    """
    Calculate observed default frequency against predicted
    default probability.

    A well-calibrated model should have predicted probabilities
    that approximately match observed frequencies across groups.
    """

    data = validate_explainability_data(
        evaluation_data,
        require_target=True,
    )

    if model is None:
        model = load_explainability_model()

    X = data[NUMERIC_FEATURES]
    y = data[TARGET]

    probabilities = model.predict_proba(X)[:, 1]

    observed_fraction, mean_predicted = calibration_curve(
        y,
        probabilities,
        n_bins=n_bins,
        strategy="quantile",
    )

    calibration_data = pd.DataFrame(
        {
            "mean_predicted_probability": mean_predicted,
            "observed_default_frequency": observed_fraction,
        }
    )

    calibration_data["absolute_calibration_gap"] = (
        calibration_data["mean_predicted_probability"]
        - calibration_data["observed_default_frequency"]
    ).abs()

    return calibration_data


# ============================================================
# 9. DECISION THRESHOLD SENSITIVITY
# ============================================================

def analyze_threshold_sensitivity(
    evaluation_data,
    model=None,
    thresholds=None,
):
    """
    Examine how different decision thresholds affect
    precision, recall, F1 and classification outcomes.

    Threshold selection should reflect the research objective
    and the relative consequences of false positives and
    false negatives.
    """

    data = validate_explainability_data(
        evaluation_data,
        require_target=True,
    )

    if model is None:
        model = load_explainability_model()

    if thresholds is None:
        thresholds = np.arange(
            0.10,
            0.91,
            0.05,
        )

    probabilities = model.predict_proba(
        data[NUMERIC_FEATURES]
    )[:, 1]

    y = data[TARGET]

    results = []

    for threshold in thresholds:

        threshold = float(threshold)

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append(
            {
                "threshold": threshold,
                "accuracy": accuracy_score(
                    y,
                    predictions,
                ),
                "precision": precision_score(
                    y,
                    predictions,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y,
                    predictions,
                    zero_division=0,
                ),
                "f1_score": f1_score(
                    y,
                    predictions,
                    zero_division=0,
                ),
                "false_positives": int(
                    (
                        (predictions == 1)
                        & (y.to_numpy() == 0)
                    ).sum()
                ),
                "false_negatives": int(
                    (
                        (predictions == 0)
                        & (y.to_numpy() == 1)
                    ).sum()
                ),
            }
        )

    return pd.DataFrame(results)


# ============================================================
# 10. DATASET QUALITY AND DISTRIBUTION ANALYSIS
# ============================================================

def analyze_dataset_quality(data):
    """
    Generate a basic data quality and distribution profile.

    This is a descriptive analysis, not a complete fairness,
    privacy or representativeness audit.
    """

    validated = validate_explainability_data(data)

    quality_rows = []

    for feature in NUMERIC_FEATURES:

        series = validated[feature]

        quality_rows.append(
            {
                "feature": feature,
                "record_count": int(len(series)),
                "missing_count": int(series.isna().sum()),
                "missing_percentage": float(
                    series.isna().mean() * 100
                ),
                "mean": (
                    float(series.mean())
                    if series.notna().any()
                    else None
                ),
                "median": (
                    float(series.median())
                    if series.notna().any()
                    else None
                ),
                "standard_deviation": (
                    float(series.std())
                    if series.notna().any()
                    else None
                ),
                "minimum": (
                    float(series.min())
                    if series.notna().any()
                    else None
                ),
                "maximum": (
                    float(series.max())
                    if series.notna().any()
                    else None
                ),
            }
        )

    quality = pd.DataFrame(quality_rows)

    correlations = validated[
        NUMERIC_FEATURES
    ].corr(method="spearman")

    return {
        "feature_quality": quality,
        "spearman_correlation": correlations,
        "record_count": int(len(validated)),
    }


# ============================================================
# 11. MODEL EVALUATION FILE
# ============================================================

def get_saved_model_evaluation():
    """
    Load the evaluation JSON generated by loan_prediction.py.
    """

    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(
            "Model evaluation file not found. "
            "Train the model first."
        )

    with open(
        EVALUATION_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def get_model_comparison():
    """
    Load cross-validation comparison of candidate models.
    """

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "Model comparison file not found. "
            "Train the model first."
        )

    return pd.read_csv(COMPARISON_PATH)


# ============================================================
# 12. COMPREHENSIVE XAI RESEARCH REPORT
# ============================================================

def generate_explainability_report(
    evaluation_data=None,
    application=None,
    model=None,
    threshold=DEFAULT_THRESHOLD,
):
    """
    Generate a consolidated research-oriented explainability report.

    Optional inputs:
        evaluation_data:
            Labelled evaluation DataFrame with nine features
            and the default target.

        application:
            One application dictionary or one-row DataFrame.

    If evaluation_data is omitted, saved training-time metrics
    and feature importance are included where available.
    """

    if model is None:
        model = load_explainability_model()

    report = {
        "framework": (
            "Explainable AI and Model Governance Framework"
        ),
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "framework_version": "2.0",
        "model_artifact": str(MODEL_PATH),
        "input_features": NUMERIC_FEATURES,
        "target": TARGET,
        "decision_threshold": float(threshold),
        "explanation_scope": [
            "Global model behaviour",
            "Local feature perturbation",
            "Financial indicator analysis",
            "Model calibration",
            "Threshold sensitivity",
            "Data quality",
        ],
        "limitations": [
            "Feature importance does not imply causality.",
            "Perturbation explanations can be affected by correlated features.",
            "Calibration results require independent labelled evaluation data.",
            "Model performance may change across time and populations.",
            "The framework does not establish regulatory compliance.",
            "The output is not an automated lending recommendation.",
        ],
    }

    # Saved global feature importance
    try:
        importance = get_feature_importance()

        report["global_feature_importance"] = (
            importance.to_dict(orient="records")
        )

    except FileNotFoundError:
        report["global_feature_importance"] = None

    # Saved model evaluation
    try:
        report["training_time_evaluation"] = (
            get_saved_model_evaluation()
        )

    except FileNotFoundError:
        report["training_time_evaluation"] = None

    # Model comparison
    try:
        comparison = get_model_comparison()

        report["model_comparison"] = (
            comparison.to_dict(orient="records")
        )

    except FileNotFoundError:
        report["model_comparison"] = None

    # Evaluation data analysis
    if evaluation_data is not None:

        evaluation_data = validate_explainability_data(
            evaluation_data,
            require_target=True,
        )

        report["independent_evaluation"] = evaluate_model(
            evaluation_data,
            model=model,
            threshold=threshold,
        )

        report["calibration_analysis"] = (
            calculate_calibration_data(
                evaluation_data,
                model=model,
            ).to_dict(orient="records")
        )

        report["threshold_sensitivity"] = (
            analyze_threshold_sensitivity(
                evaluation_data,
                model=model,
            ).to_dict(orient="records")
        )

        report["dataset_quality"] = (
            analyze_dataset_quality(
                evaluation_data
            )["feature_quality"].to_dict(orient="records")
        )

        report["evaluation_permutation_importance"] = (
            calculate_permutation_importance(
                evaluation_data,
                model=model,
            ).to_dict(orient="records")
        )

    else:

        report["independent_evaluation"] = None
        report["calibration_analysis"] = None
        report["threshold_sensitivity"] = None
        report["dataset_quality"] = None
        report["evaluation_permutation_importance"] = None

    # Individual application explanation
    if application is not None:

        local_result = explain_individual_application(
            application=application,
            model=model,
            reference_data=evaluation_data,
        )

        report["individual_application_explanation"] = {
            "original_default_probability": (
                local_result["original_default_probability"]
            ),
            "explanation_method": (
                local_result["explanation_method"]
            ),
            "reference_method": (
                local_result["reference_method"]
            ),
            "feature_analysis": (
                local_result["feature_analysis"].to_dict(
                    orient="records"
                )
            ),
            "interpretation_warning": (
                local_result["interpretation_warning"]
            ),
        }

        report["financial_indicators"] = (
            calculate_financial_indicators(
                application
            ).to_dict(orient="records")
        )

    else:

        report["individual_application_explanation"] = None
        report["financial_indicators"] = None

    # Save consolidated JSON report
    with open(
        XAI_REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            default=str,
        )

    logger.info(
        "Explainability report saved to %s",
        XAI_REPORT_PATH,
    )

    return report


# ============================================================
# 13. BACKWARD-COMPATIBLE FUNCTION
# ============================================================

def explain_loan_prediction():
    """
    Backward-compatible function used by older project modules.

    Returns global feature importance in the column format
    expected by the latest app.py.
    """

    importance = get_feature_importance()

    output = importance.rename(
        columns={
            "feature": "Feature",
            "importance_mean": "Importance",
            "importance_std": "Importance Std",
        }
    )

    return output


# ============================================================
# 14. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 65)
    print("BANKING LOAN MODEL - EXPLAINABLE AI FRAMEWORK")
    print("=" * 65)

    model = load_explainability_model()

    print("\n1. MODEL LOADED SUCCESSFULLY")

    print("\n2. GLOBAL FEATURE IMPORTANCE")

    try:

        importance = get_feature_importance()

        print(
            importance.to_string(index=False)
        )

    except FileNotFoundError as exc:

        print(f"Not available: {exc}")

    print("\n3. SAVED MODEL EVALUATION")

    try:

        evaluation = get_saved_model_evaluation()

        print(
            json.dumps(
                evaluation,
                indent=4,
            )
        )

    except FileNotFoundError as exc:

        print(f"Not available: {exc}")

    print("\n4. MODEL COMPARISON")

    try:

        comparison = get_model_comparison()

        print(
            comparison.to_string(index=False)
        )

    except FileNotFoundError as exc:

        print(f"Not available: {exc}")

    print("\n5. OPTIONAL INDEPENDENT EVALUATION")

    if TRAINING_DATA_PATH.exists():

        print(
            "Training data exists, but it is not automatically "
            "used as independent evaluation data."
        )

        print(
            "Supply a separate labelled holdout or out-of-time "
            "dataset to calculate independent XAI metrics."
        )

    else:

        print(
            "No training CSV found at:",
            TRAINING_DATA_PATH,
        )

    print("\n6. RESEARCH REPORT")

    report = generate_explainability_report(
        model=model,
    )

    print(
        "Report generated:",
        XAI_REPORT_PATH,
    )

    print("\nExplainability analysis completed.")
