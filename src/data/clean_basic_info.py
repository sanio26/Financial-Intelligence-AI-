from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "basic_info_master.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "basic_info_clean.csv"
)


def load_data():

    print("\nLoading Basic Info dataset...")

    df = pd.read_csv(INPUT_FILE)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def clean_basic_info(df):

    print("\nCleaning Basic Info...")

    # Remove accidental exported index
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Clean company identifiers
    df["company"] = (
        df["company"]
        .astype(str)
        .str.strip()
    )

    if "Company_name" in df.columns:
        df["Company_name"] = (
            df["Company_name"]
            .astype(str)
            .str.strip()
        )

    # Clean sector
    if "Sector" in df.columns:
        df["Sector"] = (
            df["Sector"]
            .astype("string")
            .str.strip()
        )

    # -----------------------------------------------
    # DUPLICATES
    # -----------------------------------------------

    duplicates = df.duplicated(
        subset=["company"]
    ).sum()

    print(
        f"Duplicate companies: {duplicates:,}"
    )

    df = df.drop_duplicates(
        subset=["company"],
        keep="first"
    )

    # -----------------------------------------------
    # NUMERIC COLUMNS
    # -----------------------------------------------

    text_columns = [
        "company",
        "Company_name",
        "Sector",
        "NSE"
    ]

    # BSE may be read as numeric or text.
    # Keep it as an identifier, not an ML number.
    if "BSE" in df.columns:

        df["BSE"] = (
            df["BSE"]
            .astype("string")
            .str.replace(".0", "", regex=False)
            .str.strip()
        )

        text_columns.append("BSE")

    numeric_columns = [
        column
        for column in df.columns
        if column not in text_columns
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # -----------------------------------------------
    # SORT
    # -----------------------------------------------

    df = df.sort_values(
        "company"
    ).reset_index(drop=True)

    return df


def quality_report(df):

    print(
        "\n========== BASIC INFO REPORT =========="
    )

    print(f"\nRows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print(
        f"Companies: {df['company'].nunique():,}"
    )

    if "Sector" in df.columns:

        print(
            f"Sectors: {df['Sector'].nunique():,}"
        )

        print("\nLargest sectors:")

        print(
            df["Sector"]
            .value_counts()
            .head(15)
        )

    print("\nMissing values:")

    report = pd.DataFrame({
        "missing": df.isnull().sum(),
        "missing_percent":
            (df.isnull().mean() * 100).round(2)
    })

    print(
        report.sort_values(
            "missing_percent",
            ascending=False
        )
    )

    print("\nFirst 5 companies:")

    display_columns = [
        column for column in [
            "company",
            "Sector",
            "BSE",
            "NSE",
            "Market Cap",
            "Current Price",
            "Stock P/E",
            "ROCE",
            "ROE",
            "Debt"
        ]
        if column in df.columns
    ]

    print(
        df[display_columns]
        .head()
        .to_string(index=False)
    )


def save_data(df):

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nClean Basic Info saved to:\n"
        f"{OUTPUT_FILE}"
    )


def main():

    df = load_data()

    df = clean_basic_info(df)

    quality_report(df)

    save_data(df)

    print(
        "\nBasic Info cleaning completed!"
    )


if __name__ == "__main__":
    main()