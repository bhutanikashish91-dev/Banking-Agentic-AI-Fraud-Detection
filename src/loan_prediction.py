"""
Explainable and Calibrated Loan Default Prediction Framework
============================================================

Academic research prototype.

Nine input features:
    monthly_income
    loan_amount
    credit_score
    previous_defaults
    existing_monthly_emi
    employment_tenure_years
    interest_rate
    loan_tenure_months
    average_bank_balance

Target:
    default = 0: No observed default
    default = 1: Observed default

Default dataset:
    data/loan_training_data.csv

Generated artifacts:
    models/loan_model.pkl
    models/model_evaluation.json
    models/model_comparison.csv
    models/feature_importance.csv

Research note:
This is an academic prototype, not a validated credit
underwriting system. Predictions must not be used as the
sole basis for real-world lending decisions.
"""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# IMPORTANT:
# Import feature engineering from a separate, stable module.
# Do not redefine engineer_features in this file.
from src.feature_engineering import (
    NUMERIC_FEATURES,
    engineer_features,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATASET_PATH = DATA_DIR / "loan_training_data.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "loan_model.pkl"
EVALUATION_PATH = MODEL_DIR / "model_evaluation.json"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"

TARGET = "default"

ENGINEERED_FEATURES = NUMERIC_FEATURES + [
    "debt_to_income_ratio",
    "loan_to_annual_income_ratio",
    "balance_to_income_ratio",
    "estimated_monthly_emi",
    "total_emi_to_income_ratio",
    "log_monthly_income",
    "log_loan_amount",
    "log_bank_balance",
]

MODEL_VERSION = "3.2"

RANDOM_STATE = 42

DEFAULT_THRESHOLD = 0.50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# 2. DATA VALIDATION
# ============================================================

def validate_dataset(data):
    """Validate and standardise the labelled training dataset."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Training data must be a pandas DataFrame."
        )

    required_columns = NUMERIC_FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            "The current model requires nine input features "
            "and one target column named 'default'."
        )

    data = data[required_columns].copy()

    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    if data[NUMERIC_FEATURES].isna().all(axis=1).any():
        raise ValueError(
            "Some records have no usable input features."
        )

    if data[TARGET].isna().any():
        raise ValueError(
            "The default target column contains missing values."
        )

    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "The target column must contain only 0 and 1."
        )

    data[TARGET] = data[TARGET].astype(int)

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "Both target classes are required: "
            "0 = No default, 1 = Default."
        )

    class_counts = data[TARGET].value_counts()

    if class_counts.min() < 5:
        raise ValueError(
            "At least five records per target class are required."
        )

    non_negative_columns = [
        "monthly_income",
        "loan_amount",
        "previous_defaults",
        "existing_monthly_emi",
        "employment_tenure_years",
        "interest_rate",
        "average_bank_balance",
    ]

    for column in non_negative_columns:
        if (data[column].dropna() < 0).any():
            raise ValueError(
                f"{column} cannot contain negative values."
            )

    if (data["loan_tenure_months"].dropna() <= 0).any():
        raise ValueError(
            "Loan tenure must be greater than zero."
        )

    invalid_credit_score = (
        (data["credit_score"] < 300)
        | (data["credit_score"] > 900)
    ).fillna(False)

    if invalid_credit_score.any():
        raise ValueError(
            "Credit score must be between 300 and 900."
        )

    return data


# ============================================================
# 3. MACHINE LEARNING PIPELINE
# ============================================================

def create_pipeline(classifier):
    """
    Create a pipeline containing:
        1. Financial feature engineering
        2. Missing-value imputation
        3. Feature scaling
        4. Classification
    """

    feature_engineering = FunctionTransformer(
        engineer_features,
        validate=False,
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="median",
                            ),
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
                    ]
                ),
                ENGINEERED_FEATURES,
            )
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            (
                "feature_engineering",
                feature_engineering,
            ),
            (
                "preprocessing",
                preprocessing,
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )


# ============================================================
# 4. CANDIDATE MODELS
# ============================================================

def get_candidate_models():
    """Return candidate classification algorithms."""

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ============================================================
# 5. CALIBRATION COMPATIBILITY
# ============================================================

def create_calibrated_model(estimator, cv_splits):
    """Create a calibrated classifier compatible with sklearn versions."""

    try:
        return CalibratedClassifierCV(
            estimator=estimator,
            method="sigmoid",
            cv=cv_splits,
        )

    except TypeError:
        # Compatibility with older scikit-learn versions.
        return CalibratedClassifierCV(
            base_estimator=estimator,
            method="sigmoid",
            cv=cv_splits,
        )


# ============================================================
# 6. DEFAULT CLASS PROBABILITY
# ============================================================

def get_default_probabilities(model, data):
    """Extract the predicted probability for default class 1."""

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The supplied model does not support predict_proba()."
        )

    probabilities = model.predict_proba(data)

    classes = np.asarray(model.classes_)

    positions = np.where(classes == 1)[0]

    if len(positions) != 1:
        raise ValueError(
            "The model does not expose default class 1."
        )

    return probabilities[:, positions[0]]


# ============================================================
# 7. MODEL TRAINING
# ============================================================

def train_loan_model(
    csv_path=None,
    data=None,
    test_size=0.20,
    cv_splits=5,
):
    """
    Train, compare, calibrate and evaluate loan default models.

    Examples:

        train_loan_model()

        train_loan_model(
            csv_path="data/loan_training_data.csv"
        )

        train_loan_model(data=my_dataframe)

    Returns a dictionary containing the trained model,
    evaluation metrics, comparison and feature importance.
    """

    # --------------------------------------------------------
    # 7.1 Load dataset
    # --------------------------------------------------------

    if data is None:

        if csv_path is None:
            csv_path = DATASET_PATH

        csv_path = Path(csv_path)

        if not csv_path.is_absolute():
            csv_path = BASE_DIR / csv_path

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Training dataset not found: {csv_path}\n"
                "Place loan_training_data.csv inside the data folder."
            )

        logger.info(
            "Loading training dataset: %s",
            csv_path,
        )

        data = pd.read_csv(csv_path)

    # --------------------------------------------------------
    # 7.2 Validate dataset
    # --------------------------------------------------------

    data = validate_dataset(data)

    X = data[NUMERIC_FEATURES].copy()
    y = data[TARGET].copy()

    logger.info("Training records: %s", len(data))
    logger.info("Class distribution: %s", y.value_counts().to_dict())

    # --------------------------------------------------------
    # 7.3 Validate configuration
    # --------------------------------------------------------

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    if cv_splits < 2:
        raise ValueError(
            "cv_splits must be at least 2."
        )

    # --------------------------------------------------------
    # 7.4 Train-test split
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    minimum_class_count = int(
        y_train.value_counts().min()
    )

    actual_cv_splits = min(
        cv_splits,
        minimum_class_count,
    )

    if actual_cv_splits < 2:
        raise ValueError(
            "Not enough training examples per class "
            "for cross-validation."
        )

    cv = StratifiedKFold(
        n_splits=actual_cv_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # --------------------------------------------------------
    # 7.5 Evaluation metrics for model comparison
    # --------------------------------------------------------

    scoring = {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "f1": "f1",
        "precision": "precision",
        "recall": "recall",
    }

    comparison_results = []

    candidate_pipelines = {}

    # --------------------------------------------------------
    # 7.6 Compare candidate models
    # --------------------------------------------------------

    logger.info(
        "Starting comparative model evaluation."
    )

    for model_name, classifier in get_candidate_models().items():

        logger.info(
            "Evaluating model: %s",
            model_name,
        )

        pipeline = create_pipeline(classifier)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        result = {
            "model": model_name,

            "roc_auc_mean": float(
                np.mean(scores["test_roc_auc"])
            ),

            "average_precision_mean": float(
                np.mean(scores["test_average_precision"])
            ),

            "f1_mean": float(
                np.mean(scores["test_f1"])
            ),

            "precision_mean": float(
                np.mean(scores["test_precision"])
            ),

            "recall_mean": float(
                np.mean(scores["test_recall"])
            ),
        }

        comparison_results.append(result)

        candidate_pipelines[model_name] = pipeline

        logger.info(
            "%s | Average Precision: %.4f",
            model_name,
            result["average_precision_mean"],
        )

    comparison_df = pd.DataFrame(
        comparison_results
    )

    comparison_df.sort_values(
        by="average_precision_mean",
        ascending=False,
        inplace=True,
    )

    comparison_df.reset_index(
        drop=True,
        inplace=True,
    )

    comparison_df.to_csv(
        COMPARISON_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 7.7 Select the best candidate
    # --------------------------------------------------------

    best_model_name = comparison_df.iloc[0]["model"]

    logger.info(
        "Selected model: %s",
        best_model_name,
    )

    best_pipeline = candidate_pipelines[
        best_model_name
    ]

    # --------------------------------------------------------
    # 7.8 Probability calibration
    # --------------------------------------------------------

    calibrated_model = create_calibrated_model(
        best_pipeline,
        actual_cv_splits,
    )

    calibrated_model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------------
    # 7.9 Holdout evaluation
    # --------------------------------------------------------

    probabilities = get_default_probabilities(
        calibrated_model,
        X_test,
    )

    predictions = (
        probabilities >= DEFAULT_THRESHOLD
    ).astype(int)

    evaluation = {
        "model_version": MODEL_VERSION,
        "selected_model": best_model_name,
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "cross_validation_splits": int(actual_cv_splits),
        "decision_threshold": DEFAULT_THRESHOLD,

        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities,
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_test,
                probabilities,
            )
        ),

        "accuracy": float(
            accuracy_score(
                y_test,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_test,
                probabilities,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).tolist(),

        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }

    with open(
        EVALUATION_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 7.10 Permutation feature importance
    # --------------------------------------------------------

    logger.info(
        "Calculating permutation feature importance."
    )

    importance_result = permutation_importance(
        calibrated_model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "feature": NUMERIC_FEATURES,

            "importance_mean": (
                importance_result.importances_mean
            ),

            "importance_std": (
                importance_result.importances_std
            ),
        }
    )

    importance_df.sort_values(
        by="importance_mean",
        ascending=False,
        inplace=True,
    )

    importance_df.reset_index(
        drop=True,
        inplace=True,
    )

    importance_df.to_csv(
        IMPORTANCE_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 7.11 Save model package
    # --------------------------------------------------------

    model_package = {
        "model": calibrated_model,
        "features": NUMERIC_FEATURES,
        "target": TARGET,
        "selected_model": best_model_name,
        "threshold": DEFAULT_THRESHOLD,
        "version": MODEL_VERSION,
    }

    joblib.dump(
        model_package,
        MODEL_PATH,
    )

    logger.info(
        "Model saved successfully: %s",
        MODEL_PATH,
    )

    logger.info(
        "Training completed successfully."
    )

    return {
        "model": calibrated_model,
        "selected_model": best_model_name,
        "evaluation": evaluation,
        "model_comparison": comparison_df,
        "feature_importance": importance_df,
        "model_path": str(MODEL_PATH),
    }


# ============================================================
# 8. OLD PICKLE COMPATIBILITY
# ============================================================

def register_pickle_compatibility():
    """
    Temporarily expose engineer_features under __main__.

    This helps load older model files that stored the function
    as __main__.engineer_features.

    Newly trained models use the stable module reference:
        src.feature_engineering.engineer_features
    """

    main_module = sys.modules.get("__main__")

    if main_module is not None:
        setattr(
            main_module,
            "engineer_features",
            engineer_features,
        )


# ============================================================
# 9. LOAD TRAINED MODEL
# ============================================================

def load_loan_model():
    """Load the saved calibrated model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Train the model first using "
            "'python -m src.loan_prediction'."
        )

    # Compatibility alias must exist before joblib.load().
    register_pickle_compatibility()

    model_package = joblib.load(
        MODEL_PATH
    )

    if (
        isinstance(model_package, dict)
        and "model" in model_package
    ):

        saved_features = model_package.get("features")

        if (
            saved_features is not None
            and list(saved_features) != NUMERIC_FEATURES
        ):
            raise ValueError(
                "The saved model uses a different feature schema. "
                "Retrain it using the current loan_prediction.py."
            )

        saved_version = model_package.get("version")

        if saved_version not in (None, MODEL_VERSION):
            logger.warning(
                "Loaded model version %s; current code version is %s.",
                saved_version,
                MODEL_VERSION,
            )

        return model_package["model"]

    # Backward compatibility for directly saved estimators.
    return model_package


# ============================================================
# 10. PREDICTION INPUT VALIDATION
# ============================================================

def validate_prediction_input(input_data):
    """
    Accept dictionary, Series or DataFrame.

    Return a DataFrame containing exactly the nine required
    features in the correct order.
    """

    if isinstance(input_data, dict):

        input_df = pd.DataFrame(
            [input_data]
        )

    elif isinstance(input_data, pd.Series):

        input_df = input_data.to_frame().T

    elif isinstance(input_data, pd.DataFrame):

        input_df = input_data.copy()

    else:

        raise TypeError(
            "Prediction input must be a dictionary, "
            "Pandas Series or DataFrame."
        )

    missing_features = [
        feature
        for feature in NUMERIC_FEATURES
        if feature not in input_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing prediction features: {missing_features}"
        )

    input_df = input_df[NUMERIC_FEATURES].copy()

    for column in NUMERIC_FEATURES:
        input_df[column] = pd.to_numeric(
            input_df[column],
            errors="coerce",
        )

    if input_df.empty:
        raise ValueError(
            "At least one loan application is required."
        )

    if input_df.isna().any().any():

        invalid_columns = input_df.columns[
            input_df.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing or invalid numeric values in: {invalid_columns}"
        )

    if (input_df["monthly_income"] <= 0).any():
        raise ValueError(
            "Monthly income must be greater than zero."
        )

    if (input_df["loan_amount"] <= 0).any():
        raise ValueError(
            "Loan amount must be greater than zero."
        )

    if (input_df["loan_tenure_months"] <= 0).any():
        raise ValueError(
            "Loan tenure must be greater than zero."
        )

    if (
        (
            (input_df["credit_score"] < 300)
            | (input_df["credit_score"] > 900)
        )
    ).any():
        raise ValueError(
            "Credit score must be between 300 and 900."
        )

    non_negative_columns = [
        "previous_defaults",
        "existing_monthly_emi",
        "employment_tenure_years",
        "interest_rate",
        "average_bank_balance",
    ]

    for column in non_negative_columns:
        if (input_df[column] < 0).any():
            raise ValueError(
                f"{column} cannot be negative."
            )

    return input_df


# ============================================================
# 11. LOAN DEFAULT PREDICTION
# ============================================================

def predict_loan_default(
    input_data,
    model=None,
    decision_threshold=None,
):
    """
    Predict default probability for one or multiple applications.

    Accepted input:
        Dictionary
        Pandas Series
        Pandas DataFrame

    Returns:
        Dictionary for one application.
        DataFrame for multiple applications.
    """

    if model is None:
        model = load_loan_model()

    input_df = validate_prediction_input(
        input_data
    )

    # Read threshold from the saved model package.
    if decision_threshold is None:

        decision_threshold = DEFAULT_THRESHOLD

        if MODEL_PATH.exists():

            register_pickle_compatibility()

            package = joblib.load(
                MODEL_PATH
            )

            if isinstance(package, dict):
                decision_threshold = package.get(
                    "threshold",
                    DEFAULT_THRESHOLD,
                )

    if not 0 < decision_threshold < 1:
        raise ValueError(
            "Decision threshold must be between 0 and 1."
        )

    probabilities = get_default_probabilities(
        model,
        input_df,
    )

    results = []

    for index, probability in enumerate(probabilities):

        probability = float(probability)

        if probability < 0.30:
            risk_category = "LOW"

        elif probability < 0.60:
            risk_category = "MEDIUM"

        else:
            risk_category = "HIGH"

        predicted_class = int(
            probability >= decision_threshold
        )

        results.append(
            {
                "application_index": int(index),

                "estimated_default_probability": round(
                    probability,
                    4,
                ),

                "estimated_non_default_probability": round(
                    1 - probability,
                    4,
                ),

                "predicted_default_class": predicted_class,

                "risk_category": risk_category,

                "decision_threshold": float(
                    decision_threshold
                ),
            }
        )

    if len(results) == 1:
        return results[0]

    return pd.DataFrame(results)


# ============================================================
# 12. MODEL EVALUATION INFORMATION
# ============================================================

def get_model_evaluation():
    """Load saved model evaluation metrics."""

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


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

def get_feature_importance():
    """Load permutation feature importance."""

    if not IMPORTANCE_PATH.exists():
        raise FileNotFoundError(
            "Feature importance file not found. "
            "Train the model first."
        )

    return pd.read_csv(
        IMPORTANCE_PATH
    )


# ============================================================
# 14. MODEL COMPARISON
# ============================================================

def get_model_comparison():
    """Load comparative model evaluation results."""

    if not COMPARISON_PATH.exists():
        raise FileNotFoundError(
            "Model comparison file not found. "
            "Train the model first."
        )

    return pd.read_csv(
        COMPARISON_PATH
    )


# ============================================================
# 15. COMMAND-LINE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\nLOAN DEFAULT PREDICTION FRAMEWORK")
    print("=================================")

    print("\nDataset location:")
    print(DATASET_PATH)

    training_result = train_loan_model()

    print("\nMODEL TRAINING COMPLETED")
    print("========================")

    print(
        "\nSelected Model:",
        training_result["selected_model"],
    )

    print("\nEvaluation Metrics:")

    print(
        json.dumps(
            training_result["evaluation"],
            indent=4,
        )
    )

    print("\nModel Comparison:")

    print(
        training_result["model_comparison"].to_string(
            index=False
        )
    )

    print("\nPermutation Feature Importance:")

    print(
        training_result["feature_importance"].to_string(
            index=False
        )
    )

    print("\nGenerated Model:")

    print(
        training_result["model_path"]
    )

    print("\nAll training artifacts generated successfully.")