
import pandas as pd

from sklearn.ensemble import IsolationForest


def detect_suspicious_applications(data):

    model = IsolationForest(
        n_estimators=50,
        contamination=0.10,
        random_state=42
    )

    predictions = model.fit_predict(data)

    results = data.copy()

    results["fraud_flag"] = [
        "Potential anomaly" if x == -1 else "Normal"
        for x in predictions
    ]

    return results


if __name__ == "__main__":

    sample = pd.DataFrame({

        "loan_amount": [
            100000, 120000, 150000,
            180000, 900000, 110000
        ],

        "monthly_income": [
            40000, 50000, 60000,
            55000, 25000, 45000
        ],

        "previous_defaults": [
            0, 0, 0, 1, 3, 0
        ]

    })

    print(
        detect_suspicious_applications(sample)
    )
