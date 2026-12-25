
import joblib
import pandas as pd


def explain_loan_prediction():

    model = joblib.load(
        "models/loan_model.pkl"
    )

    feature_names = [
        "income",
        "loan_amount",
        "credit_score",
        "previous_defaults"
    ]

    importance = pd.DataFrame({

        "Feature": feature_names,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(importance)

    return importance


if __name__ == "__main__":

    explain_loan_prediction()
