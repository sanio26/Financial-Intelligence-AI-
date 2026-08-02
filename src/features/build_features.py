from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_master.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_features.csv"
)


def safe_divide(numerator, denominator):
    """
    Divide while preventing division by zero.
    """

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


def load_data():

    print("\nLoading master financial dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def prepare_data(df):

    print("\nPreparing data...")

    df = df.sort_values(
        ["company", "year"]
    ).reset_index(drop=True)

    # Preference Capital is generally absent when
    # the company has no preference capital.
    df["Preference Capital"] = (
        df["Preference Capital"].fillna(0)
    )

    return df


def build_profitability_features(df):

    print("Creating profitability features...")

    df["net_profit_margin"] = safe_divide(
        df["Net Profit"],
        df["Sales"]
    )

    df["operating_margin"] = safe_divide(
        df["Operating Profit"],
        df["Sales"]
    )

    df["return_on_assets"] = safe_divide(
        df["Net Profit"],
        df["Total Assets"]
    )

    df["interest_coverage"] = safe_divide(
        df["Operating Profit"],
        df["Interest"]
    )

    return df


def build_leverage_features(df):

    print("Creating leverage features...")

    # Approximate shareholder equity
    df["shareholder_equity"] = (
        df["Equity Capital"]
        + df["Reserves"].fillna(0)
        + df["Preference Capital"].fillna(0)
    )

    df["debt_to_equity"] = safe_divide(
        df["Borrowings"],
        df["shareholder_equity"]
    )

    df["debt_to_assets"] = safe_divide(
        df["Borrowings"],
        df["Total Assets"]
    )

    return df


def build_cashflow_features(df):

    print("Creating cash-flow features...")

    df["operating_cashflow_to_assets"] = safe_divide(
        df["Cash from Operating Activity"],
        df["Total Assets"]
    )

    # This ratio is most interpretable when profit is positive.
    df["cashflow_to_profit"] = np.where(
        df["Net Profit"] > 0,
        safe_divide(
            df["Cash from Operating Activity"],
            df["Net Profit"]
        ),
        np.nan
    )

    return df


def build_growth_features(df):

    print("Creating growth features...")

    grouped = df.groupby(
        "company",
        group_keys=False
    )

    df["sales_growth"] = (
        grouped["Sales"]
        .pct_change(fill_method=None)
    )

    df["profit_growth"] = (
        grouped["Net Profit"]
        .pct_change(fill_method=None)
    )

    df["debt_growth"] = (
        grouped["Borrowings"]
        .pct_change(fill_method=None)
    )

    df["asset_growth"] = (
        grouped["Total Assets"]
        .pct_change(fill_method=None)
    )

    df["operating_cashflow_growth"] = (
        grouped["Cash from Operating Activity"]
        .pct_change(fill_method=None)
    )

    return df


def build_risk_flags(df):

    print("Creating risk flags...")

    df["negative_profit"] = (
        df["Net Profit"] < 0
    ).astype(int)

    df["negative_operating_cashflow"] = (
        df["Cash from Operating Activity"] < 0
    ).astype(int)

    df["high_leverage_flag"] = (
        df["debt_to_equity"] > 2
    ).astype(int)

    df["low_interest_coverage_flag"] = (
        (df["interest_coverage"] < 1.5)
        & df["interest_coverage"].notna()
    ).astype(int)

    return df


def replace_infinite_values(df):

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


def quality_report(df):

    print(
        "\n========== FEATURE ENGINEERING REPORT =========="
    )

    print(f"\nRows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    feature_columns = [
        "net_profit_margin",
        "operating_margin",
        "return_on_assets",
        "interest_coverage",
        "shareholder_equity",
        "debt_to_equity",
        "debt_to_assets",
        "operating_cashflow_to_assets",
        "cashflow_to_profit",
        "sales_growth",
        "profit_growth",
        "debt_growth",
        "asset_growth",
        "operating_cashflow_growth",
        "negative_profit",
        "negative_operating_cashflow",
        "high_leverage_flag",
        "low_interest_coverage_flag",
    ]

    print("\nCreated features:")

    for feature in feature_columns:
        print(f"- {feature}")

    print("\nMissing values in engineered features:")

    report = pd.DataFrame({
        "missing": df[feature_columns].isnull().sum(),
        "missing_percent": (
            df[feature_columns].isnull().mean() * 100
        ).round(2),
    })

    print(report.to_string())

    print("\nFeature statistics:")

    print(
        df[feature_columns]
        .describe()
        .T
        .round(3)
        .to_string()
    )

    print("\nRisk flag counts:")

    flag_columns = [
        "negative_profit",
        "negative_operating_cashflow",
        "high_leverage_flag",
        "low_interest_coverage_flag",
    ]

    for column in flag_columns:

        print(
            f"{column}: "
            f"{int(df[column].sum()):,}"
        )


def save_data(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nFeature dataset saved to:\n"
        f"{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = prepare_data(df)

    df = build_profitability_features(df)

    df = build_leverage_features(df)

    df = build_cashflow_features(df)

    df = build_growth_features(df)

    df = build_risk_flags(df)

    df = replace_infinite_values(df)

    quality_report(df)

    save_data(df)

    print(
        "\nFeature engineering completed successfully!"
    )


if __name__ == "__main__":
    main()