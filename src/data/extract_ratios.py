from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

OUTPUT_FILE = (
    PROCESSED_DATA_DIR
    / "ratios_master.csv"
)


def find_company_folders():

    company_folders = []

    for path in RAW_DATA_DIR.rglob("*"):

        if path.is_dir():

            ratio_file = path / "Ratios.csv"

            if ratio_file.exists():
                company_folders.append(path)

    return company_folders


def read_ratios(company_folder):

    file_path = company_folder / "Ratios.csv"

    try:

        df = pd.read_csv(file_path)

        if df.empty:
            return None

        first_column = df.columns[0]

        # Metrics currently stored as rows
        # Convert them into columns
        df = df.set_index(first_column).T

        df.reset_index(inplace=True)

        df.rename(
            columns={"index": "year"},
            inplace=True
        )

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


def extract_all_ratios():

    company_folders = find_company_folders()

    print(
        f"\nFound {len(company_folders)} company folders.\n"
    )

    all_companies = []

    for number, folder in enumerate(
        company_folders,
        start=1
    ):

        df = read_ratios(folder)

        if df is not None:
            all_companies.append(df)

        if number % 100 == 0:

            print(
                f"Processed "
                f"{number}/{len(company_folders)} companies"
            )

    if not all_companies:

        print("No ratio data extracted.")
        return

    master_df = pd.concat(
        all_companies,
        ignore_index=True
    )

    master_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nRatio extraction completed!")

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
        master_df.head()
        .to_string(index=False)
    )


if __name__ == "__main__":

    extract_all_ratios()