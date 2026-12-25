
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score

import joblib


def train_loan_model():

    data = pd.DataFrame({

        "income": [
            30000, 50000, 70000, 90000,
            25000, 40000, 80000, 100000,
            35000, 60000, 75000, 45000
        ],

        "loan_amount": [
            200000, 150000, 100000, 120000,
            250000, 200000, 150000, 100000,
            220000, 130000, 90000, 240000
        ],

        "credit_score": [
            550, 720, 780, 800,
            500, 610, 750, 820,
            570, 700, 760, 530
        ],

        "previous_defaults": [
            2, 0, 0, 0, 3, 1,
            0, 0, 2, 0, 0, 2
        ],

        "default": [
            1, 0, 0, 0, 1, 1,
            0, 0, 1, 0, 0, 1
        ]

    })

    X = data.drop("default", axis=1)

    y = data["default"]

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )
    )

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print(
        "ROC AUC:",
        roc_auc_score(y_test, probabilities)
    )

    joblib.dump(
        model,
        "models/loan_model.pkl"
    )

    return model


if __name__ == "__main__":

    train_loan_model()
