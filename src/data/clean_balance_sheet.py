from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "balance_sheet_master.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "balance_sheet_clean.csv"
)


def load_data():

    print("\nLoading Balance Sheet dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def clean_balance_sheet(df):

    print("\nCleaning Balance Sheet...")

    # -----------------------------------------------
    # COMPANY NAME
    # -----------------------------------------------

    df["company"] = (
        df["company"]
        .astype(str)
        .str.strip()
    )

    # -----------------------------------------------
    # YEAR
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

    financial_columns = [
        column
        for column in df.columns
        if column not in ["company", "year"]
    ]

    for column in financial_columns:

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
        "\n========== BALANCE SHEET REPORT =========="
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

    # Check important columns

    print("\nImportant column statistics:")

    columns = [
        "Equity Capital",
        "Reserves",
        "Borrowings",
        "Total Liabilities",
        "Total Assets"
    ]

    existing = [
        column
        for column in columns
        if column in df.columns
    ]

    print(
        df[existing]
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
        f"\nClean Balance Sheet saved to:\n"
        f"{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = clean_balance_sheet(df)

    quality_report(df)

    save_data(df)

    print(
        "\nBalance Sheet cleaning completed!"
    )


if __name__ == "__main__":
    main()