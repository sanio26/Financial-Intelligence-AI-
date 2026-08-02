from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_ml_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
)


TARGET = "financial_distress_next_year"


FEATURES = [

    # Profitability
    "net_profit_margin",
    "operating_margin",
    "return_on_assets",
    "interest_coverage",

    # Leverage
    "debt_to_equity",
    "debt_to_assets",

    # Cash flow
    "operating_cashflow_to_assets",
    "cashflow_to_profit",

    # Growth
    "sales_growth",
    "profit_growth",
    "debt_growth",
    "asset_growth",
    "operating_cashflow_growth",

    # Existing operational ratios
    "Debtor Days",
    "Inventory Days",
    "Days Payable",
    "Cash Conversion Cycle",
    "Working Capital Days",
    "ROCE %",

    # Sector
    "Sector",
]


def load_data():

    print("\nLoading ML dataset...")

    df = pd.read_csv(INPUT_FILE)

    # Only observations with a real future target
    df = df[
        df[TARGET].notna()
    ].copy()

    df[TARGET] = df[TARGET].astype(int)

    print(f"Rows with target: {len(df):,}")
    print(f"Companies: {df['company'].nunique():,}")

    return df


def select_features(df):

    columns = [
        "company",
        "year",
        TARGET,
    ] + FEATURES

    df = df[columns].copy()

    return df


def temporal_split(df):

    print("\nCreating temporal splits...")

    train = df[
        df["year"] <= 2018
    ].copy()

    validation = df[
        df["year"].between(2019, 2020)
    ].copy()

    test = df[
        df["year"].between(2021, 2022)
    ].copy()

    return train, validation, test


def split_report(name, df):

    print(
        f"\n========== {name.upper()} =========="
    )

    print(f"Rows: {len(df):,}")

    print(
        f"Companies: "
        f"{df['company'].nunique():,}"
    )

    print(
        f"Years: "
        f"{df['year'].min()} - {df['year'].max()}"
    )

    counts = (
        df[TARGET]
        .value_counts()
        .sort_index()
    )

    percentages = (
        df[TARGET]
        .value_counts(normalize=True)
        .sort_index()
        * 100
    )

    print("\nTarget distribution:")

    for value in counts.index:

        label = (
            "Healthy"
            if value == 0
            else "Distress"
        )

        print(
            f"{label}: "
            f"{counts[value]:,} "
            f"({percentages[value]:.2f}%)"
        )


def save_splits(
    train,
    validation,
    test
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    validation.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False
    )

    test.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    print(
        f"\nML datasets saved to:\n{OUTPUT_DIR}"
    )


def main():

    df = load_data()

    df = select_features(df)

    train, validation, test = temporal_split(df)

    split_report(
        "Training Set",
        train
    )

    split_report(
        "Validation Set",
        validation
    )

    split_report(
        "Test Set",
        test
    )

    save_splits(
        train,
        validation,
        test
    )

    print(
        "\nTemporal ML split completed!"
    )


if __name__ == "__main__":
    main()