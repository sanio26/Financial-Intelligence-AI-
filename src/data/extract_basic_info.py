from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "basic_info_master.csv"
)


# ---------------------------------------------------------
# FIND BASIC INFO FILES
# ---------------------------------------------------------

def find_basic_info_files():

    return list(
        RAW_DATA_DIR.rglob("*_Basic_Info.csv")
    )


# ---------------------------------------------------------
# READ ONE BASIC INFO FILE
# ---------------------------------------------------------

def read_basic_info(file_path):

    try:

        df = pd.read_csv(file_path)

        if df.empty:
            return None

        # Parent folder is the company name
        company_name = file_path.parent.name

        # Add company identifier
        df.insert(
            0,
            "company",
            company_name
        )

        return df

    except Exception as error:

        print(
            f"Error reading {file_path.name}: {error}"
        )

        return None


# ---------------------------------------------------------
# EXTRACT ALL BASIC INFO
# ---------------------------------------------------------

def extract_all_basic_info():

    files = find_basic_info_files()

    print(
        f"\nFound {len(files)} Basic Info files.\n"
    )

    all_companies = []

    for number, file_path in enumerate(
        files,
        start=1
    ):

        df = read_basic_info(file_path)

        if df is not None:
            all_companies.append(df)

        if number % 100 == 0:

            print(
                f"Processed "
                f"{number}/{len(files)} companies"
            )

    if not all_companies:

        print("No Basic Info data extracted.")
        return

    master_df = pd.concat(
        all_companies,
        ignore_index=True
    )

    master_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        "\nBasic Info extraction completed!"
    )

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

    print("\nFirst 10 rows:")

    print(
        master_df
        .head(10)
        .to_string(index=False)
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    extract_all_basic_info()