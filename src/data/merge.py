from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_FILE = (
    DATA_DIR
    / "financial_master.csv"
)


# ---------------------------------------------------------
# LOAD DATASETS
# ---------------------------------------------------------

def load_datasets():

    print("\nLoading datasets...")

    profit_loss = pd.read_csv(
        DATA_DIR / "profit_loss_clean.csv"
    )

    balance_sheet = pd.read_csv(
        DATA_DIR / "balance_sheet_clean.csv"
    )

    cash_flow = pd.read_csv(
        DATA_DIR / "cash_flow_clean.csv"
    )

    ratios = pd.read_csv(
        DATA_DIR / "ratios_clean.csv"
    )

    basic_info = pd.read_csv(
        DATA_DIR / "basic_info_clean.csv"
    )

    print(
        f"Profit & Loss: {len(profit_loss):,}"
    )

    print(
        f"Balance Sheet: {len(balance_sheet):,}"
    )

    print(
        f"Cash Flow: {len(cash_flow):,}"
    )

    print(
        f"Ratios: {len(ratios):,}"
    )

    print(
        f"Basic Info: {len(basic_info):,}"
    )

    return (
        profit_loss,
        balance_sheet,
        cash_flow,
        ratios,
        basic_info
    )


# ---------------------------------------------------------
# CHECK KEYS
# ---------------------------------------------------------

def check_keys(df, name):

    duplicates = df.duplicated(
        subset=["company", "year"]
    ).sum()

    print(
        f"{name} duplicate keys: {duplicates:,}"
    )


# ---------------------------------------------------------
# MERGE HISTORICAL DATA
# ---------------------------------------------------------

def merge_historical(
    profit_loss,
    balance_sheet,
    cash_flow,
    ratios
):

    print("\nChecking merge keys...")

    check_keys(
        profit_loss,
        "Profit & Loss"
    )

    check_keys(
        balance_sheet,
        "Balance Sheet"
    )

    check_keys(
        cash_flow,
        "Cash Flow"
    )

    check_keys(
        ratios,
        "Ratios"
    )

    print("\nMerging historical datasets...")

    # Profit & Loss is our base table.

    master = profit_loss.merge(
        balance_sheet,
        on=["company", "year"],
        how="left",
        validate="one_to_one"
    )

    print(
        f"After Balance Sheet: {len(master):,}"
    )

    master = master.merge(
        cash_flow,
        on=["company", "year"],
        how="left",
        validate="one_to_one"
    )

    print(
        f"After Cash Flow: {len(master):,}"
    )

    master = master.merge(
        ratios,
        on=["company", "year"],
        how="left",
        validate="one_to_one"
    )

    print(
        f"After Ratios: {len(master):,}"
    )

    return master


# ---------------------------------------------------------
# ADD SAFE COMPANY METADATA
# ---------------------------------------------------------

def add_company_metadata(
    master,
    basic_info
):

    print("\nAdding company metadata...")

    metadata_columns = [
        "company",
        "Sector",
        "BSE",
        "NSE"
    ]

    metadata_columns = [
        column
        for column in metadata_columns
        if column in basic_info.columns
    ]

    metadata = (
        basic_info[metadata_columns]
        .drop_duplicates(
            subset=["company"]
        )
    )

    master = master.merge(
        metadata,
        on="company",
        how="left",
        validate="many_to_one"
    )

    return master


# ---------------------------------------------------------
# QUALITY REPORT
# ---------------------------------------------------------

def quality_report(master):

    print(
        "\n========== MASTER DATA REPORT =========="
    )

    print(
        f"\nRows: {len(master):,}"
    )

    print(
        f"Columns: {len(master.columns)}"
    )

    print(
        f"Companies: "
        f"{master['company'].nunique():,}"
    )

    print(
        f"Year range: "
        f"{master['year'].min()} - "
        f"{master['year'].max()}"
    )

    duplicates = master.duplicated(
        subset=["company", "year"]
    ).sum()

    print(
        f"Duplicate company-year rows: "
        f"{duplicates:,}"
    )

    print("\nMissing values:")

    missing_report = pd.DataFrame({
        "missing":
            master.isnull().sum(),

        "missing_percent":
            (
                master.isnull().mean()
                * 100
            ).round(2)
    })

    print(
        missing_report.sort_values(
            "missing_percent",
            ascending=False
        ).to_string()
    )

    print("\nColumns:")

    for column in master.columns:
        print(f"- {column}")

    print("\nFirst 5 rows:")

    print(
        master.head()
        .to_string(index=False)
    )


# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

def save_master(master):

    master = master.sort_values(
        ["company", "year"]
    ).reset_index(drop=True)

    master.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nMaster dataset saved to:\n"
        f"{OUTPUT_FILE}"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    (
        profit_loss,
        balance_sheet,
        cash_flow,
        ratios,
        basic_info
    ) = load_datasets()

    master = merge_historical(
        profit_loss,
        balance_sheet,
        cash_flow,
        ratios
    )

    master = add_company_metadata(
        master,
        basic_info
    )

    quality_report(master)

    save_master(master)

    print(
        "\nMaster dataset created successfully!"
    )


if __name__ == "__main__":
    main()