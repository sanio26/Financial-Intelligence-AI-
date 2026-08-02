from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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

THRESHOLD = 0.29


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


def load_test_data():

    print("\nLoading untouched test dataset...")

    test = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    X_test = test[FEATURES].copy()

    y_test = test[TARGET].astype(int)

    print(f"Test rows: {len(test):,}")

    print(
        f"Companies: "
        f"{test['company'].nunique():,}"
    )

    print(
        f"Years: "
        f"{test['year'].min()} - "
        f"{test['year'].max()}"
    )

    print(
        f"Distress cases: "
        f"{int(y_test.sum()):,}"
    )

    return test, X_test, y_test


def load_model():

    print("\nLoading final model...")

    model = joblib.load(
        MODEL_PATH
    )

    return model


def evaluate(
    model,
    X_test,
    y_test
):

    print(
        "\n========== FINAL TEST PERFORMANCE =========="
    )

    probabilities = (
        model.predict_proba(X_test)[:, 1]
    )

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    print(
        f"\nDecision Threshold: {THRESHOLD:.2f}"
    )

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    matrix = confusion_matrix(
        y_test,
        predictions
    )

    print("\nConfusion Matrix:")

    print(matrix)

    tn, fp, fn, tp = matrix.ravel()

    print("\nDetailed results:")

    print(
        f"True Negatives:  {tn:,}"
    )

    print(
        f"False Positives: {fp:,}"
    )

    print(
        f"False Negatives: {fn:,}"
    )

    print(
        f"True Positives:  {tp:,}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            digits=4,
            zero_division=0
        )
    )

    return probabilities, predictions


def save_predictions(
    test,
    probabilities,
    predictions
):

    results = test[
        [
            "company",
            "year",
            "Sector",
            TARGET
        ]
    ].copy()

    results["risk_probability"] = (
        probabilities
    )

    results["predicted_distress"] = (
        predictions
    )

    results["risk_score"] = (
        results["risk_probability"] * 100
    ).round(2)

    output_path = (
        DATA_DIR
        / "final_test_predictions.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nPredictions saved to:\n"
        f"{output_path}"
    )


def show_examples(
    test,
    probabilities,
    predictions
):

    examples = test[
        [
            "company",
            "year",
            "Sector",
            TARGET
        ]
    ].copy()

    examples["risk_probability"] = (
        probabilities
    )

    examples["prediction"] = (
        predictions
    )

    examples = examples.sort_values(
        "risk_probability",
        ascending=False
    )

    print(
        "\n========== HIGHEST PREDICTED RISK =========="
    )

    print(
        examples.head(15)
        .to_string(index=False)
    )


def main():

    (
        test,
        X_test,
        y_test
    ) = load_test_data()

    model = load_model()

    (
        probabilities,
        predictions
    ) = evaluate(
        model,
        X_test,
        y_test
    )

    save_predictions(
        test,
        probabilities,
        predictions
    )

    show_examples(
        test,
        probabilities,
        predictions
    )

    print(
        "\nFinal model evaluation completed!"
    )


if __name__ == "__main__":
    main()