
"""
Explainable Multi-Method Loan Anomaly Detection Framework
---------------------------------------------------------

Academic research prototype.

Methods:
1. Isolation Forest
2. Local Outlier Factor (novelty detection)
3. Ensemble anomaly scoring
4. Financial feature engineering
5. Explainable anomaly investigation
6. Optional supervised evaluation using known labels

Important:
An anomaly is NOT proof of fraud or loan default.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "loan_amount",
    "monthly_income",
    "previous_defaults"
]

DEFAULT_CONTAMINATION = 0.10

RISK_THRESHOLDS = {
    "HIGH": 0.80,
    "MEDIUM": 0.60
}


# ---------------------------------------------------------
# CONFIGURATION CLASS
# ---------------------------------------------------------

@dataclass
class AnomalyConfig:

    contamination: float = DEFAULT_CONTAMINATION

    n_estimators: int = 200

    random_state: int = RANDOM_STATE

    ensemble_weights: tuple = (0.60, 0.40)

    high_risk_threshold: float = 0.80

    medium_risk_threshold: float = 0.60

    n_neighbors: int = 5


# ---------------------------------------------------------
# DATA VALIDATION
# ---------------------------------------------------------

def validate_input(data: pd.DataFrame) -> pd.DataFrame:

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if not 0 < DEFAULT_CONTAMINATION < 0.5:
        raise ValueError(
            "Contamination must be between 0 and 0.5."
        )

    result = data.copy()

    for column in REQUIRED_COLUMNS:

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

    if result[REQUIRED_COLUMNS].isna().all(axis=1).any():
        raise ValueError(
            "Some applications have no usable financial inputs."
        )

    if (result["loan_amount"].dropna() < 0).any():
        raise ValueError("Loan amount cannot be negative.")

    if (result["monthly_income"].dropna() < 0).any():
        raise ValueError("Monthly income cannot be negative.")

    if (result["previous_defaults"].dropna() < 0).any():
        raise ValueError("Previous defaults cannot be negative.")

    return result


# ---------------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------------

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:

    features = data[REQUIRED_COLUMNS].copy()

    # Loan amount / annual income.
    annual_income = (
        features["monthly_income"] * 12
    )

    features["loan_to_annual_income"] = np.where(
        annual_income > 0,
        features["loan_amount"] / annual_income,
        np.nan
    )

    # Log transformation reduces extreme-value influence.
    features["log_loan_amount"] = np.log1p(
        features["loan_amount"]
    )

    features["log_monthly_income"] = np.log1p(
        features["monthly_income"]
    )

    features["default_history"] = features[
        "previous_defaults"
    ]

    features.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    return features


# ---------------------------------------------------------
# EXPLAINABILITY
# ---------------------------------------------------------

def explain_anomaly(
    row: pd.Series,
    reference: pd.DataFrame
) -> str:

    explanations = []

    for column in REQUIRED_COLUMNS:

        median = reference[column].median()

        q1 = reference[column].quantile(0.25)

        q3 = reference[column].quantile(0.75)

        iqr = q3 - q1

        value = row[column]

        if pd.isna(value):
            continue

        if iqr == 0:
            continue

        deviation = abs(value - median) / iqr

        if deviation >= 2:

            explanations.append(
                f"{column} is unusually "
                f"{'high' if value > median else 'low'}"
            )

    if not explanations:

        return (
            "Combined anomaly score indicates unusual "
            "behaviour; no individual extreme feature "
            "was identified."
        )

    return "; ".join(explanations)


# ---------------------------------------------------------
# MAIN RESEARCH FRAMEWORK
# ---------------------------------------------------------

class LoanAnomalyDetectionFramework:

    def __init__(
        self,
        config: Optional[AnomalyConfig] = None
    ):

        self.config = config or AnomalyConfig()

        if not (
            0 < self.config.contamination < 0.5
        ):
            raise ValueError(
                "Contamination must be between 0 and 0.5."
            )

        if not (
            0 <= self.config.medium_risk_threshold
            < self.config.high_risk_threshold
            <= 1
        ):
            raise ValueError(
                "Invalid risk thresholds."
            )

        if (
            len(self.config.ensemble_weights) != 2
            or any(w < 0 for w in self.config.ensemble_weights)
            or sum(self.config.ensemble_weights) <= 0
        ):
            raise ValueError(
                "Two non-negative ensemble weights are required."
            )

        total_weight = sum(
            self.config.ensemble_weights
        )

        self.weights = tuple(
            w / total_weight
            for w in self.config.ensemble_weights
        )

        self.scaler = RobustScaler()

        self.imputation_values = None

        self.isolation_forest = None

        self.local_outlier_factor = None

        self.reference_data = None

        self.feature_columns = None

        self.is_fitted = False

    # -----------------------------------------------------
    # MODEL TRAINING
    # -----------------------------------------------------

    def fit(self, training_data: pd.DataFrame):

        training_data = validate_input(training_data)

        if len(training_data) < max(
            10,
            self.config.n_neighbors + 2
        ):
            raise ValueError(
                "Use a larger reference dataset. "
                "At least 10 applications are required "
                "for this research prototype."
            )

        features = engineer_features(training_data)

        # Learn missing-value replacements from reference data.
        self.imputation_values = features.median()

        features = features.fillna(
            self.imputation_values
        )

        self.feature_columns = list(features.columns)

        scaled_features = self.scaler.fit_transform(
            features
        )

        self.isolation_forest = IsolationForest(
            n_estimators=self.config.n_estimators,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            n_jobs=-1
        )

        self.isolation_forest.fit(
            scaled_features
        )

        neighbors = min(
            self.config.n_neighbors,
            len(training_data) - 1
        )

        # Novelty detection allows scoring unseen applications.
        self.local_outlier_factor = LocalOutlierFactor(
            n_neighbors=neighbors,
            contamination=self.config.contamination,
            novelty=True
        )

        self.local_outlier_factor.fit(
            scaled_features
        )

        self.reference_data = training_data[
            REQUIRED_COLUMNS
        ].copy()

        self.is_fitted = True

        return self

    # -----------------------------------------------------
    # SCORE NORMALISATION
    # -----------------------------------------------------

    @staticmethod
    def normalize_scores(scores: np.ndarray) -> np.ndarray:

        minimum = np.min(scores)

        maximum = np.max(scores)

        if np.isclose(minimum, maximum):

            return np.zeros(len(scores))

        return (
            (scores - minimum) /
            (maximum - minimum)
        )

    # -----------------------------------------------------
    # RISK CLASSIFICATION
    # -----------------------------------------------------

    def classify_risk(self, score: float) -> str:

        if score >= self.config.high_risk_threshold:

            return "HIGH"

        if score >= self.config.medium_risk_threshold:

            return "MEDIUM"

        return "LOW"

    # -----------------------------------------------------
    # INFERENCE
    # -----------------------------------------------------

    def predict(
        self,
        application_data: pd.DataFrame
    ) -> pd.DataFrame:

        if not self.is_fitted:

            raise RuntimeError(
                "Train the framework using fit() first."
            )

        applications = validate_input(
            application_data
        )

        features = engineer_features(
            applications
        )

        features = features.reindex(
            columns=self.feature_columns
        )

        features = features.fillna(
            self.imputation_values
        )

        scaled = self.scaler.transform(
            features
        )

        # Isolation Forest decision function:
        # Lower values indicate more anomalous observations.
        if_scores = -self.isolation_forest.score_samples(
            scaled
        )

        # LOF decision function:
        # Lower values indicate more anomalous observations.
        lof_scores = -self.local_outlier_factor.score_samples(
            scaled
        )

        # Combine both methods using normalised scores.
        if_normalized = self.normalize_scores(
            if_scores
        )

        lof_normalized = self.normalize_scores(
            lof_scores
        )

        combined = (
            self.weights[0] * if_normalized
            + self.weights[1] * lof_normalized
        )

        results = applications.copy()

        results["isolation_forest_score"] = if_normalized

        results["local_outlier_factor_score"] = lof_normalized

        results["ensemble_anomaly_score"] = combined

        results["anomaly_percentile"] = (
            pd.Series(combined)
            .rank(pct=True)
            .to_numpy() * 100
        )

        results["risk_level"] = [
            self.classify_risk(score)
            for score in combined
        ]

        results["fraud_flag"] = np.where(
            self.isolation_forest.predict(scaled) == -1,
            "Potential anomaly",
            "Normal"
        )

        results["investigation_explanation"] = [
            explain_anomaly(
                applications.iloc[i],
                self.reference_data
            )
            for i in range(len(applications))
        ]

        results["investigation_priority"] = (
            results["ensemble_anomaly_score"]
            .rank(method="first", ascending=False)
            .astype(int)
        )

        return results.sort_values(
            "ensemble_anomaly_score",
            ascending=False
        ).reset_index(drop=True)

    # -----------------------------------------------------
    # RESEARCH SUMMARY
    # -----------------------------------------------------

    def generate_research_summary(
        self,
        results: pd.DataFrame
    ) -> dict:

        if results.empty:
            raise ValueError("No results to summarise.")

        return {
            "total_applications": int(len(results)),

            "potential_anomalies": int(
                (results["fraud_flag"] == "Potential anomaly").sum()
            ),

            "high_risk_applications": int(
                (results["risk_level"] == "HIGH").sum()
            ),

            "medium_risk_applications": int(
                (results["risk_level"] == "MEDIUM").sum()
            ),

            "low_risk_applications": int(
                (results["risk_level"] == "LOW").sum()
            ),

            "mean_anomaly_score": float(
                results["ensemble_anomaly_score"].mean()
            ),

            "maximum_anomaly_score": float(
                results["ensemble_anomaly_score"].max()
            ),

            "anomaly_detection_rate": float(
                (
                    results["fraud_flag"] == "Potential anomaly"
                ).mean() * 100
            )
        }

    # -----------------------------------------------------
    # OPTIONAL SUPERVISED EVALUATION
    # -----------------------------------------------------

    @staticmethod
    def evaluate(
        actual_labels,
        anomaly_scores,
        threshold=0.5
    ) -> dict:

        """
        Evaluate against independently verified labels.

        actual_labels:
            1 = confirmed anomaly/fraud
            0 = normal

        anomaly_scores:
            Continuous anomaly scores from the model.

        These metrics are meaningful only when labels
        are independently verified and representative.
        """

        y_true = np.asarray(actual_labels)

        scores = np.asarray(anomaly_scores)

        if len(y_true) != len(scores):
            raise ValueError(
                "Labels and scores must have equal length."
            )

        if not np.isin(y_true, [0, 1]).all():
            raise ValueError(
                "Labels must contain only 0 and 1."
            )

        predictions = (
            scores >= threshold
        ).astype(int)

        output = {
            "precision": float(
                precision_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_true,
                    predictions,
                    zero_division=0
                )
            ),

            "confusion_matrix": confusion_matrix(
                y_true,
                predictions
            ).tolist()
        }

        if len(np.unique(y_true)) == 2:

            output["roc_auc"] = float(
                roc_auc_score(
                    y_true,
                    scores
                )
            )

        else:

            output["roc_auc"] = None

        return output


# ---------------------------------------------------------
# BACKWARD-COMPATIBLE FUNCTION
# ---------------------------------------------------------

def detect_suspicious_applications(
    data: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION
) -> pd.DataFrame:

    """
    Compatibility wrapper for the original function.

    Fits and scores the supplied batch.
    For research deployment, prefer fitting a framework
    on reference data and scoring new applications.
    """

    config = AnomalyConfig(
        contamination=contamination
    )

    framework = LoanAnomalyDetectionFramework(
        config=config
    )

    framework.fit(data)

    return framework.predict(data)


# ---------------------------------------------------------
# RESEARCH EXECUTION
# ---------------------------------------------------------

if __name__ == "__main__":

    sample = pd.DataFrame({

        "loan_amount": [
            100000, 120000, 150000,
            180000, 900000, 110000,
            140000, 160000, 130000,
            125000, 170000, 115000
        ],

        "monthly_income": [
            40000, 50000, 60000,
            55000, 25000, 45000,
            52000, 58000, 48000,
            47000, 62000, 43000
        ],

        "previous_defaults": [
            0, 0, 0, 1, 3, 0,
            0, 1, 0, 0, 0, 0
        ]

    })

    config = AnomalyConfig(
        contamination=0.10,
        n_estimators=200,
        random_state=42,
        n_neighbors=5
    )

    framework = LoanAnomalyDetectionFramework(
        config=config
    )

    framework.fit(sample)

    results = framework.predict(sample)

    summary = framework.generate_research_summary(
        results
    )

    print("\nLOAN ANOMALY DETECTION RESULTS")

    print(results.to_string(index=False))

    print("\nRESEARCH SUMMARY")

    print(pd.Series(summary))
