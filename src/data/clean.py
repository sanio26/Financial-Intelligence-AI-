from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "profit_loss_master.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "profit_loss_clean.csv"
)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

def load_data():

    print("\nLoading Profit & Loss dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


# ---------------------------------------------------------
# CLEAN DATA
# ---------------------------------------------------------

def clean_profit_loss(df):

    print("\nCleaning dataset...")

    # Remove spaces from company names
    df["company"] = df["company"].astype(str).str.strip()

    # -----------------------------------------------------
    # REMOVE TTM
    # -----------------------------------------------------

    ttm_count = (
        df["year"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("TTM")
        .sum()
    )

    print(f"Removing {ttm_count:,} TTM rows")

    df = df[
        ~df["year"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq("TTM")
    ].copy()

    # -----------------------------------------------------
    # EXTRACT YEAR
    # Mar 2019 -> 2019
    # -----------------------------------------------------

    df["year"] = pd.to_numeric(
        df["year"]
        .astype(str)
        .str.extract(r"(\d{4})")[0],
        errors="coerce"
    )

    invalid_years = df["year"].isna().sum()

    print(
        f"Rows with invalid year: {invalid_years:,}"
    )

    # Remove rows without valid year
    df = df.dropna(subset=["year"])

    df["year"] = df["year"].astype(int)

    # -----------------------------------------------------
    # REMOVE DUPLICATES
    # -----------------------------------------------------

    duplicate_count = df.duplicated(
        subset=["company", "year"]
    ).sum()

    print(
        f"Duplicate company-year rows: {duplicate_count:,}"
    )

    df = df.drop_duplicates(
        subset=["company", "year"],
        keep="first"
    )

    # -----------------------------------------------------
    # HANDLE SPECIAL FINANCIAL-SECTOR COLUMNS
    # -----------------------------------------------------

    special_columns = [
        "Revenue",
        "Financing Profit",
        "Financing Margin %"
    ]

    existing_special_columns = [
        col
        for col in special_columns
        if col in df.columns
    ]

    df = df.drop(
        columns=existing_special_columns
    )

    print(
        "Removed sparse financing-specific columns:",
        existing_special_columns
    )

    # -----------------------------------------------------
    # ENSURE FINANCIAL COLUMNS ARE NUMERIC
    # -----------------------------------------------------

    financial_columns = [
        col
        for col in df.columns
        if col not in ["company", "year"]
    ]

    for column in financial_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # -----------------------------------------------------
    # SORT DATA
    # -----------------------------------------------------

    df = df.sort_values(
        by=["company", "year"]
    ).reset_index(drop=True)

    return df


# ---------------------------------------------------------
# DATA QUALITY REPORT
# ---------------------------------------------------------

def quality_report(df):

    print("\n========== CLEAN DATA REPORT ==========")

    print(f"\nRows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print(
        f"Companies: {df['company'].nunique():,}"
    )

    print(
        f"Year range: {df['year'].min()} - {df['year'].max()}"
    )

    print("\nMissing values:")

    missing = df.isnull().sum()

    missing_percent = (
        df.isnull().mean() * 100
    ).round(2)

    report = pd.DataFrame({
        "missing": missing,
        "missing_percent": missing_percent
    })

    print(report)

    print("\nFirst 10 rows:")

    print(
        df.head(10).to_string(index=False)
    )


# ---------------------------------------------------------
# SAVE DATA
# ---------------------------------------------------------

def save_data(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nClean dataset saved to:\n{OUTPUT_FILE}"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    df = load_data()

    df = clean_profit_loss(df)

    quality_report(df)

    save_data(df)

    print("\nCleaning completed successfully!")


if __name__ == "__main__":
    main()