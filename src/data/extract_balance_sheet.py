from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR
    / "balance_sheet_master.csv"
)


# ---------------------------------------------------------
# FIND COMPANY FOLDERS
# ---------------------------------------------------------

def find_company_folders():

    company_folders = []

    for path in RAW_DATA_DIR.rglob("*"):

        if path.is_dir():

            balance_file = (
                path / "Yearly_Balance_Sheet.csv"
            )

            if balance_file.exists():
                company_folders.append(path)

    return company_folders


# ---------------------------------------------------------
# READ ONE BALANCE SHEET
# ---------------------------------------------------------

def read_balance_sheet(company_folder):

    file_path = (
        company_folder
        / "Yearly_Balance_Sheet.csv"
    )

    try:

        df = pd.read_csv(file_path)

        if df.empty:
            return None

        first_column = df.columns[0]

        # Financial metrics become columns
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
# EXTRACT ALL BALANCE SHEETS
# ---------------------------------------------------------

def extract_all_balance_sheets():

    company_folders = find_company_folders()

    print(
        f"\nFound {len(company_folders)} company folders.\n"
    )

    all_companies = []

    for number, folder in enumerate(
        company_folders,
        start=1
    ):

        df = read_balance_sheet(folder)

        if df is not None:
            all_companies.append(df)

        if number % 100 == 0:

            print(
                f"Processed "
                f"{number}/{len(company_folders)} companies"
            )

    if not all_companies:

        print("No balance sheet data extracted.")
        return

    master_df = pd.concat(
        all_companies,
        ignore_index=True
    )

    master_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nBalance Sheet extraction completed!")

    print(
        f"Rows: {len(master_df):,}"
    )

    print(
        f"Columns: {len(master_df.columns)}"
    )

    print(
        f"Companies: "
        f"{master_df['company'].nunique():,}"
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )

    print("\nColumns:")

    for column in master_df.columns:
        print(f"- {column}")

    print("\nFirst 5 rows:")

    print(
        master_df.head().to_string(index=False)
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    extract_all_balance_sheets()