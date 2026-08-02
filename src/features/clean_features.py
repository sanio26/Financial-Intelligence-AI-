from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_features.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_features_clean.csv"
)


def load_data():

    print("\nLoading engineered features...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def clean_extreme_values(df):

    print("\nCleaning extreme feature values...")

    columns_to_clip = [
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
    ]

    for column in columns_to_clip:

        if column not in df.columns:
            continue

        valid = df[column].dropna()

        if valid.empty:
            continue

        lower = valid.quantile(0.01)
        upper = valid.quantile(0.99)

        before = (
            (df[column] < lower)
            | (df[column] > upper)
        ).sum()

        df[column] = df[column].clip(
            lower=lower,
            upper=upper
        )

        print(
            f"{column}: clipped {before:,} values "
            f"to [{lower:.3f}, {upper:.3f}]"
        )

    return df


def report(df):

    print(
        "\n========== CLEAN FEATURE REPORT =========="
    )

    columns = [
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
    ]

    print(
        df[columns]
        .describe()
        .T
        .round(3)
        .to_string()
    )


def save_data(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nClean features saved to:\n{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = clean_extreme_values(df)

    report(df)

    save_data(df)

    print("\nFeature cleaning completed!")


if __name__ == "__main__":
    main()