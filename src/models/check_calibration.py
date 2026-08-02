from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gradient_boosting_risk_model.joblib"
)

TARGET = "financial_distress_next_year"


NUMERIC_FEATURES = [
    "net_profit_margin",
    "operating_margin",
    "return_on_assets",
    "interest_coverage",
    "debt_to_equity",
    "debt_to_assets",
    "operating_cashflow_to_assets",
    "cashflow_to_profit",
    "sales_growth",
    "profit_growth",
    "debt_growth",
    "asset_growth",
    "operating_cashflow_growth",
    "Debtor Days",
    "Inventory Days",
    "Days Payable",
    "Cash Conversion Cycle",
    "Working Capital Days",
    "ROCE %",
]

CATEGORICAL_FEATURES = [
    "Sector"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


def load_data():

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    return validation, test


def load_model():

    return joblib.load(
        MODEL_PATH
    )


def get_probabilities(model, df):

    X = df[FEATURES]

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    return probabilities


def calibration_report(
    df,
    probabilities,
    name
):

    y = df[TARGET].astype(int)

    print(
        f"\n========== {name} CALIBRATION =========="
    )

    brier = brier_score_loss(
        y,
        probabilities
    )

    print(
        f"\nBrier Score: {brier:.4f}"
    )

    report = pd.DataFrame({
        "actual": y,
        "probability": probabilities
    })

    bins = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0
    ]

    report["probability_bucket"] = pd.cut(
        report["probability"],
        bins=bins,
        include_lowest=True
    )

    calibration = (
        report
        .groupby(
            "probability_bucket",
            observed=False
        )
        .agg(
            observations=(
                "actual",
                "size"
            ),
            average_prediction=(
                "probability",
                "mean"
            ),
            actual_distress_rate=(
                "actual",
                "mean"
            )
        )
    )

    calibration[
        "average_prediction"
    ] = (
        calibration[
            "average_prediction"
        ] * 100
    ).round(2)

    calibration[
        "actual_distress_rate"
    ] = (
        calibration[
            "actual_distress_rate"
        ] * 100
    ).round(2)

    print(
        "\nProbability Bucket Calibration:"
    )

    print(
        calibration.to_string()
    )


def main():

    validation, test = load_data()

    model = load_model()

    validation_probabilities = (
        get_probabilities(
            model,
            validation
        )
    )

    test_probabilities = (
        get_probabilities(
            model,
            test
        )
    )

    calibration_report(
        validation,
        validation_probabilities,
        "VALIDATION"
    )

    calibration_report(
        test,
        test_probabilities,
        "TEST"
    )

    print(
        "\nCalibration analysis completed!"
    )


if __name__ == "__main__":
    main()