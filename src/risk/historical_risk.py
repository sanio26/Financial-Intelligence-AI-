from pathlib import Path

import joblib
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "gradient_boosting_risk_model.joblib"
)

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "financial_features_clean.csv"
)


# ============================================================
# FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "net_profit_margin",
    "operating_margin",
    "return_on_assets",
    "interest_coverage",
    "debt_to_equity",
    "debt_to_assets",
    "operating_cashflow_to_assets",
    "cashflow_to_profit",
    "sales_growth",
    "profit_growth",
    "debt_growth",
    "asset_growth",
    "operating_cashflow_growth",
    "Debtor Days",
    "Inventory Days",
    "Days Payable",
    "Cash Conversion Cycle",
    "Working Capital Days",
    "ROCE %",
]

CATEGORICAL_FEATURES = [
    "Sector"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)


# ============================================================
# LOAD MODEL + DATA
# ============================================================

def load_resources():

    print(
        "\nLoading model and historical financial data..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    df = pd.read_csv(
        DATA_PATH
    )

    df = df.sort_values(
        ["company", "year"]
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Companies: "
        f"{df['company'].nunique():,}"
    )

    return model, df


# ============================================================
# RISK LEVEL
# ============================================================

def get_risk_level(score):

    if score < 20:
        return "LOW"

    elif score < 40:
        return "MODERATE"

    elif score < 70:
        return "HIGH"

    else:
        return "VERY HIGH"


# ============================================================
# COMPANY SEARCH
# ============================================================

def search_companies(
    query,
    df,
    limit=10
):

    matches = (
        df[
            df["company"]
            .str.contains(
                query,
                case=False,
                na=False
            )
        ]["company"]
        .drop_duplicates()
        .head(limit)
        .tolist()
    )

    return matches


# ============================================================
# CALCULATE HISTORICAL RISK
# ============================================================

def calculate_historical_risk(
    company_name,
    model,
    df
):

    company_data = df[
        df["company"]
        .str.lower()
        == company_name.lower()
    ].copy()

    if company_data.empty:
        return None

    company_data = (
        company_data
        .sort_values("year")
        .reset_index(drop=True)
    )

    X = company_data[
        FEATURES
    ].copy()

    probabilities = (
        model.predict_proba(X)[:, 1]
    )

    company_data[
        "risk_probability"
    ] = probabilities

    company_data[
        "risk_score"
    ] = (
        company_data[
            "risk_probability"
        ] * 100
    ).round(2)

    company_data[
        "risk_level"
    ] = (
        company_data[
            "risk_score"
        ].apply(
            get_risk_level
        )
    )

    return company_data


# ============================================================
# TREND DETECTION
# ============================================================

def detect_risk_trend(
    history
):

    if history is None:
        return "UNKNOWN"

    if len(history) < 2:
        return "INSUFFICIENT DATA"

    # Use up to the latest 3 observations.
    recent = (
        history
        .sort_values("year")
        .tail(3)
        .copy()
    )

    first_score = (
        recent.iloc[0][
            "risk_score"
        ]
    )

    latest_score = (
        recent.iloc[-1][
            "risk_score"
        ]
    )

    change = (
        latest_score
        - first_score
    )

    # Risk increased significantly
    if change >= 10:
        return "DETERIORATING"

    # Risk decreased significantly
    elif change <= -10:
        return "IMPROVING"

    else:
        return "STABLE"


# ============================================================
# TREND DETAILS
# ============================================================

def calculate_trend_details(
    history
):

    if history is None:
        return None

    if len(history) < 2:
        return None

    recent = (
        history
        .sort_values("year")
        .tail(3)
        .copy()
    )

    start_year = int(
        recent.iloc[0]["year"]
    )

    latest_year = int(
        recent.iloc[-1]["year"]
    )

    start_score = float(
        recent.iloc[0][
            "risk_score"
        ]
    )

    latest_score = float(
        recent.iloc[-1][
            "risk_score"
        ]
    )

    change = round(
        latest_score
        - start_score,
        2
    )

    return {
        "start_year":
            start_year,

        "latest_year":
            latest_year,

        "start_score":
            start_score,

        "latest_score":
            latest_score,

        "change":
            change,
    }


# ============================================================
# RISK STATISTICS
# ============================================================

def calculate_statistics(
    history
):

    scores = history[
        "risk_score"
    ]

    highest_index = (
        scores.idxmax()
    )

    lowest_index = (
        scores.idxmin()
    )

    statistics = {

        "average_risk":
            round(
                scores.mean(),
                2
            ),

        "highest_risk":
            round(
                scores.max(),
                2
            ),

        "highest_risk_year":
            int(
                history.loc[
                    highest_index,
                    "year"
                ]
            ),

        "lowest_risk":
            round(
                scores.min(),
                2
            ),

        "lowest_risk_year":
            int(
                history.loc[
                    lowest_index,
                    "year"
                ]
            ),

        "latest_risk":
            round(
                scores.iloc[-1],
                2
            ),
    }

    return statistics


# ============================================================
# PRINT HISTORICAL TABLE
# ============================================================

def print_history(
    company_name,
    history
):

    print(
        "\n=============================================="
    )

    print(
        "        HISTORICAL RISK INTELLIGENCE"
    )

    print(
        "=============================================="
    )

    print(
        f"\nCompany: {company_name}"
    )

    print(
        f"Sector: "
        f"{history.iloc[-1]['Sector']}"
    )

    print(
        "\n========== RISK HISTORY =========="
    )

    display = history[
        [
            "year",
            "risk_score",
            "risk_level"
        ]
    ].copy()

    display.columns = [
        "Year",
        "Risk Score",
        "Risk Level"
    ]

    print(
        "\n"
        + display.to_string(
            index=False
        )
    )


# ============================================================
# PRINT TREND
# ============================================================

def print_trend(
    history
):

    trend = detect_risk_trend(
        history
    )

    details = (
        calculate_trend_details(
            history
        )
    )

    print(
        "\n========== RECENT RISK TREND =========="
    )

    print(
        f"\nTrend: {trend}"
    )

    if details is not None:

        print(
            f"Period: "
            f"{details['start_year']} "
            f"to "
            f"{details['latest_year']}"
        )

        print(
            f"Starting Risk Score: "
            f"{details['start_score']:.2f}"
        )

        print(
            f"Latest Risk Score: "
            f"{details['latest_score']:.2f}"
        )

        change = details[
            "change"
        ]

        if change > 0:

            print(
                f"Risk Change: "
                f"+{change:.2f} points"
            )

        else:

            print(
                f"Risk Change: "
                f"{change:.2f} points"
            )


# ============================================================
# PRINT STATISTICS
# ============================================================

def print_statistics(
    history
):

    statistics = (
        calculate_statistics(
            history
        )
    )

    print(
        "\n========== HISTORICAL SUMMARY =========="
    )

    print(
        f"\nAverage Risk Score: "
        f"{statistics['average_risk']:.2f}"
    )

    print(
        f"Highest Risk Score: "
        f"{statistics['highest_risk']:.2f} "
        f"({statistics['highest_risk_year']})"
    )

    print(
        f"Lowest Risk Score: "
        f"{statistics['lowest_risk']:.2f} "
        f"({statistics['lowest_risk_year']})"
    )

    print(
        f"Latest Risk Score: "
        f"{statistics['latest_risk']:.2f}"
    )


# ============================================================
# SAVE COMPANY HISTORY
# ============================================================

def save_history(
    company_name,
    history
):

    output_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "risk_history"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    safe_name = (
        company_name
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    output_path = (
        output_dir
        / f"{safe_name}_risk_history.csv"
    )

    output_columns = [
        "company",
        "year",
        "Sector",
        "risk_probability",
        "risk_score",
        "risk_level",
        "return_on_assets",
        "interest_coverage",
        "debt_to_equity",
        "operating_margin",
        "net_profit_margin",
        "operating_cashflow_to_assets",
        "ROCE %",
    ]

    available_columns = [
        column
        for column in output_columns
        if column in history.columns
    ]

    history[
        available_columns
    ].to_csv(
        output_path,
        index=False
    )

    print(
        "\nHistorical risk data saved to:"
    )

    print(
        output_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    model, df = (
        load_resources()
    )

    print(
        "\n=============================================="
    )

    print(
        "     FINANCIAL RISK TREND ANALYZER"
    )

    print(
        "=============================================="
    )

    query = input(
        "\nSearch company: "
    ).strip()

    if not query:

        print(
            "\nPlease enter a company name."
        )

        return

    matches = (
        search_companies(
            query,
            df
        )
    )

    if not matches:

        print(
            "\nNo companies found."
        )

        return

    print(
        "\nMatches:"
    )

    for index, company in enumerate(
        matches,
        start=1
    ):

        print(
            f"{index}. {company}"
        )

    try:

        selection = int(
            input(
                "\nSelect company number: "
            )
        )

        if (
            selection < 1
            or selection > len(matches)
        ):

            raise IndexError

        company_name = (
            matches[
                selection - 1
            ]
        )

    except (
        ValueError,
        IndexError
    ):

        print(
            "\nInvalid selection."
        )

        return

    history = (
        calculate_historical_risk(
            company_name,
            model,
            df
        )
    )

    if history is None:

        print(
            "\nUnable to calculate "
            "historical risk."
        )

        return

    print_history(
        company_name,
        history
    )

    print_trend(
        history
    )

    print_statistics(
        history
    )

    save_history(
        company_name,
        history
    )

    print(
        "\n=============================================="
    )

    print(
        "Historical risk analysis completed!"
    )

    print(
        "=============================================="
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()