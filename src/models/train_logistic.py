from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
)

MODEL_DIR = PROJECT_ROOT / "models"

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


def load_data():

    print("\nLoading ML datasets...")

    train = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    print(f"Training rows: {len(train):,}")
    print(f"Validation rows: {len(validation):,}")

    return train, validation


def prepare_xy(df):

    features = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    X = df[features].copy()

    y = df[TARGET].astype(int)

    return X, y


def build_pipeline():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            ),
        ]
    )

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            ),
        ]
    )

    return pipeline


def evaluate_model(
    model,
    X,
    y,
    name
):

    print(
        f"\n========== {name} =========="
    )

    predictions = model.predict(X)

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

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

    roc_auc = roc_auc_score(
        y,
        probabilities
    )

    pr_auc = average_precision_score(
        y,
        probabilities
    )

    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y,
            predictions
        )
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y,
            predictions,
            digits=4,
            zero_division=0
        )
    )


def save_model(model):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / "logistic_risk_model.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"\nModel saved to:\n{model_path}"
    )


def main():

    train, validation = load_data()

    X_train, y_train = prepare_xy(
        train
    )

    X_validation, y_validation = prepare_xy(
        validation
    )

    print("\nBuilding pipeline...")

    model = build_pipeline()

    print("Training Logistic Regression...")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed!")

    evaluate_model(
        model,
        X_train,
        y_train,
        "TRAINING PERFORMANCE"
    )

    evaluate_model(
        model,
        X_validation,
        y_validation,
        "VALIDATION PERFORMANCE"
    )

    save_model(model)

    print(
        "\nLogistic Regression baseline completed!"
    )


if __name__ == "__main__":
    main()