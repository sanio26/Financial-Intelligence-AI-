from pathlib import Path

import joblib
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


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

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "explainability"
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


def load_resources():

    print("\nLoading model and validation dataset...")

    model = joblib.load(
        MODEL_PATH
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    X = validation[FEATURES].copy()

    y = validation[TARGET].astype(int)

    print(
        f"Validation rows: {len(validation):,}"
    )

    return model, X, y


def baseline_performance(
    model,
    X,
    y
):

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    auc = roc_auc_score(
        y,
        probabilities
    )

    print(
        f"\nBaseline ROC-AUC: {auc:.4f}"
    )


def calculate_importance(
    model,
    X,
    y
):

    print(
        "\nCalculating permutation importance..."
    )

    print(
        "This may take a little time."
    )

    result = permutation_importance(
        model,
        X,
        y,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    importance = pd.DataFrame({
        "feature": X.columns,
        "importance_mean":
            result.importances_mean,
        "importance_std":
            result.importances_std
    })

    importance = (
        importance
        .sort_values(
            "importance_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return importance


def print_report(importance):

    print(
        "\n========== GLOBAL FEATURE IMPORTANCE =========="
    )

    display = importance.copy()

    display[
        "importance_mean"
    ] = display[
        "importance_mean"
    ].round(5)

    display[
        "importance_std"
    ] = display[
        "importance_std"
    ].round(5)

    print(
        display.to_string(
            index=False
        )
    )


def save_results(importance):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = (
        OUTPUT_DIR
        / "permutation_importance.csv"
    )

    importance.to_csv(
        path,
        index=False
    )

    print(
        f"\nFeature importance saved to:\n{path}"
    )


def main():

    model, X, y = load_resources()

    baseline_performance(
        model,
        X,
        y
    )

    importance = calculate_importance(
        model,
        X,
        y
    )

    print_report(
        importance
    )

    save_results(
        importance
    )

    print(
        "\nGlobal explainability completed!"
    )


if __name__ == "__main__":
    main()