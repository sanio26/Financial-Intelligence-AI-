from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ratios_master.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ratios_clean.csv"
)


def load_data():

    print("\nLoading Ratios dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def clean_ratios(df):

    print("\nCleaning Ratios dataset...")

    # Clean company names
    df["company"] = (
        df["company"]
        .astype(str)
        .str.strip()
    )

    # -----------------------------------------------
    # YEAR
    # 2012-03-01 -> 2012
    # -----------------------------------------------

    df["year"] = pd.to_datetime(
        df["year"],
        errors="coerce"
    ).dt.year

    invalid_years = df["year"].isna().sum()

    print(
        f"Rows with invalid year: {invalid_years:,}"
    )

    df = df.dropna(
        subset=["year"]
    )

    df["year"] = df["year"].astype(int)

    # -----------------------------------------------
    # NUMERIC COLUMNS
    # -----------------------------------------------

    ratio_columns = [
        column
        for column in df.columns
        if column not in ["company", "year"]
    ]

    for column in ratio_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # -----------------------------------------------
    # DUPLICATES
    # -----------------------------------------------

    duplicates = df.duplicated(
        subset=["company", "year"]
    ).sum()

    print(
        f"Duplicate company-year rows: {duplicates:,}"
    )

    df = df.drop_duplicates(
        subset=["company", "year"],
        keep="first"
    )

    # -----------------------------------------------
    # SORT
    # -----------------------------------------------

    df = df.sort_values(
        ["company", "year"]
    ).reset_index(drop=True)

    return df


def quality_report(df):

    print(
        "\n========== RATIOS REPORT =========="
    )

    print(f"\nRows: {len(df):,}")

    print(
        f"Companies: {df['company'].nunique():,}"
    )

    print(
        f"Year range: "
        f"{df['year'].min()} - {df['year'].max()}"
    )

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")

    report = pd.DataFrame({

        "missing":
            df.isnull().sum(),

        "missing_percent":
            (df.isnull().mean() * 100).round(2)

    })

    print(report)

    print("\nRatio statistics:")

    ratio_columns = [
        column
        for column in df.columns
        if column not in ["company", "year"]
    ]

    print(
        df[ratio_columns]
        .describe()
        .round(2)
    )

    print("\nFirst 5 rows:")

    print(
        df.head()
        .to_string(index=False)
    )


def save_data(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nClean Ratios saved to:\n"
        f"{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = clean_ratios(df)

    quality_report(df)

    save_data(df)

    print(
        "\nRatios cleaning completed!"
    )


if __name__ == "__main__":
    main()