from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_features_clean.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_ml_dataset.csv"
)


def load_data():

    print("\nLoading clean feature dataset...")

    df = pd.read_csv(INPUT_FILE)

    df = df.sort_values(
        ["company", "year"]
    ).reset_index(drop=True)

    print(f"Rows: {len(df):,}")
    print(f"Companies: {df['company'].nunique():,}")

    return df


def create_current_distress_signals(df):

    print("\nCreating distress signals...")

    df["distress_negative_profit"] = (
        df["Net Profit"] < 0
    ).astype(int)

    df["distress_negative_cashflow"] = (
        df["Cash from Operating Activity"] < 0
    ).astype(int)

    df["distress_low_interest_coverage"] = (
        (df["interest_coverage"] < 1.5)
        & df["interest_coverage"].notna()
    ).astype(int)

    df["distress_negative_equity"] = (
        df["shareholder_equity"] < 0
    ).astype(int)

    signal_columns = [
        "distress_negative_profit",
        "distress_negative_cashflow",
        "distress_low_interest_coverage",
        "distress_negative_equity",
    ]

    df["distress_signal_count"] = (
        df[signal_columns].sum(axis=1)
    )

    return df


def create_future_target(df):

    print("Creating next-year target...")

    grouped = df.groupby("company")

    # Get following observation
    df["target_year"] = (
        grouped["year"].shift(-1)
    )

    df["future_distress_signal_count"] = (
        grouped["distress_signal_count"]
        .shift(-1)
    )

    # IMPORTANT:
    # Only use the following row if it is actually
    # the next calendar year.
    df["has_next_year"] = (
        df["target_year"]
        == df["year"] + 1
    )

    df["financial_distress_next_year"] = np.where(
        df["has_next_year"],
        (
            df["future_distress_signal_count"] >= 2
        ).astype(int),
        np.nan
    )

    return df


def target_report(df):

    print(
        "\n========== TARGET REPORT =========="
    )

    valid = df[
        df["financial_distress_next_year"]
        .notna()
    ].copy()

    print(
        f"\nRows with valid next-year target: "
        f"{len(valid):,}"
    )

    print(
        f"Companies with valid target: "
        f"{valid['company'].nunique():,}"
    )

    print("\nTarget distribution:")

    counts = (
        valid["financial_distress_next_year"]
        .value_counts()
        .sort_index()
    )

    percentages = (
        valid["financial_distress_next_year"]
        .value_counts(normalize=True)
        .sort_index()
        * 100
    )

    for value in counts.index:

        label = (
            "Healthy / lower risk"
            if value == 0
            else "Financial distress"
        )

        print(
            f"{int(value)} ({label}): "
            f"{counts[value]:,} "
            f"({percentages[value]:.2f}%)"
        )

    print("\nFuture distress signal distribution:")

    print(
        valid["future_distress_signal_count"]
        .value_counts()
        .sort_index()
    )

    print("\nTarget distribution by year:")

    yearly = pd.crosstab(
        valid["year"],
        valid["financial_distress_next_year"]
    )

    print(yearly.tail(10).to_string())

    print("\nTarget distribution by major sectors:")

    major_sectors = (
        valid["Sector"]
        .value_counts()
        .head(10)
        .index
    )

    sector_report = (
        valid[
            valid["Sector"].isin(major_sectors)
        ]
        .groupby("Sector")[
            "financial_distress_next_year"
        ]
        .agg(["count", "mean"])
    )

    sector_report["distress_percent"] = (
        sector_report["mean"] * 100
    ).round(2)

    print(
        sector_report[
            ["count", "distress_percent"]
        ]
        .sort_values(
            "distress_percent",
            ascending=False
        )
        .to_string()
    )


def save_dataset(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nML dataset saved to:\n{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = create_current_distress_signals(df)

    df = create_future_target(df)

    target_report(df)

    save_dataset(df)

    print("\nTarget creation completed!")


if __name__ == "__main__":
    main()