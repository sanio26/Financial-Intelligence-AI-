from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# FIND COMPANY FOLDERS
# ---------------------------------------------------------

def find_company_folders():
    """
    Find folders containing company financial data.
    """

    company_folders = []

    for path in RAW_DATA_DIR.rglob("*"):
        if path.is_dir():

            profit_loss_file = path / "Yearly_Profit_Loss.csv"

            if profit_loss_file.exists():
                company_folders.append(path)

    return company_folders


# ---------------------------------------------------------
# READ ONE COMPANY'S PROFIT & LOSS
# ---------------------------------------------------------

def read_profit_loss(company_folder):
    """
    Read and transform one company's yearly
    Profit & Loss statement.
    """

    file_path = company_folder / "Yearly_Profit_Loss.csv"

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            return None

        # First column contains financial metric names
        first_column = df.columns[0]

        # Convert rows (Sales, Profit, Expenses...)
        # into columns
        df = df.set_index(first_column).T

        df.reset_index(inplace=True)

        df.rename(
            columns={"index": "year"},
            inplace=True
        )

        # Add company name
        df.insert(
            0,
            "company",
            company_folder.name
        )

        return df

    except Exception as error:

        print(
            f"Error reading {company_folder.name}: {error}"
        )

        return None


# ---------------------------------------------------------
# EXTRACT ALL COMPANIES
# ---------------------------------------------------------

def extract_all_profit_loss():

    company_folders = find_company_folders()

    print(
        f"\nFound {len(company_folders)} company folders.\n"
    )

    all_companies = []

    for number, folder in enumerate(
        company_folders,
        start=1
    ):

        df = read_profit_loss(folder)

        if df is not None:
            all_companies.append(df)

        if number % 100 == 0:
            print(
                f"Processed {number}/{len(company_folders)} companies"
            )

    if not all_companies:
        print("No data extracted.")
        return

    master_df = pd.concat(
        all_companies,
        ignore_index=True
    )

    output_file = (
        PROCESSED_DATA_DIR
        / "profit_loss_master.csv"
    )

    master_df.to_csv(
        output_file,
        index=False
    )

    print("\nExtraction completed!")
    print(f"Rows: {len(master_df):,}")
    print(f"Columns: {len(master_df.columns)}")
    print(f"Companies: {master_df['company'].nunique():,}")

    print(
        f"\nSaved to:\n{output_file}"
    )

    print("\nFirst 5 rows:")
    print(master_df.head())


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":
    extract_all_profit_loss()