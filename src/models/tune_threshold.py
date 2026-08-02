from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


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

    print("\nLoading validation data...")

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    X = validation[FEATURES].copy()

    y = validation[TARGET].astype(int)

    print(f"Validation rows: {len(validation):,}")
    print(f"Distress cases: {y.sum():,}")

    return X, y


def load_model():

    print("\nLoading Gradient Boosting model...")

    model = joblib.load(MODEL_PATH)

    return model


def evaluate_thresholds(model, X, y):

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    results = []

    thresholds = np.arange(
        0.10,
        0.71,
        0.01
    )

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y,
            predictions,
            zero_division=0
        )

        accuracy = accuracy_score(
            y,
            predictions
        )

        results.append({
            "threshold": round(
                float(threshold),
                2
            ),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
        })

    return pd.DataFrame(results), probabilities


def print_selected_thresholds(results):

    print(
        "\n========== THRESHOLD COMPARISON =========="
    )

    selected = results[
        results["threshold"].isin([
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
        ])
    ].copy()

    print(
        selected.round(4)
        .to_string(index=False)
    )


def find_best_f1(results):

    best_index = (
        results["f1"].idxmax()
    )

    best = results.loc[
        best_index
    ]

    print(
        "\n========== BEST F1 THRESHOLD =========="
    )

    print(
        f"Threshold: {best['threshold']:.2f}"
    )

    print(
        f"Precision: {best['precision']:.4f}"
    )

    print(
        f"Recall:    {best['recall']:.4f}"
    )

    print(
        f"F1:        {best['f1']:.4f}"
    )

    print(
        f"Accuracy:  {best['accuracy']:.4f}"
    )

    return float(
        best["threshold"]
    )


def find_high_recall_threshold(results):

    candidates = results[
        results["recall"] >= 0.75
    ]

    print(
        "\n========== >= 75% RECALL OPTION =========="
    )

    if candidates.empty:

        print(
            "No threshold achieved 75% recall."
        )

        return None

    best_index = (
        candidates["precision"]
        .idxmax()
    )

    best = candidates.loc[
        best_index
    ]

    print(
        f"Threshold: {best['threshold']:.2f}"
    )

    print(
        f"Precision: {best['precision']:.4f}"
    )

    print(
        f"Recall:    {best['recall']:.4f}"
    )

    print(
        f"F1:        {best['f1']:.4f}"
    )

    return float(
        best["threshold"]
    )


def confusion_report(
    probabilities,
    y,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y,
        predictions
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    print(
        "\n========== CONFUSION MATRIX "
        f"AT {threshold:.2f} =========="
    )

    print(matrix)

    print(f"\nTrue Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")


def main():

    X, y = load_data()

    model = load_model()

    results, probabilities = (
        evaluate_thresholds(
            model,
            X,
            y
        )
    )

    print_selected_thresholds(
        results
    )

    best_threshold = (
        find_best_f1(results)
    )

    find_high_recall_threshold(
        results
    )

    confusion_report(
        probabilities,
        y,
        best_threshold
    )

    print(
        "\nThreshold analysis completed!"
    )


if __name__ == "__main__":
    main()