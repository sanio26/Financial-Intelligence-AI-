from pathlib import Path

import joblib
import pandas as pd

from src.explainability.local_explainability import explain_company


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

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "validation.csv"
)


# ============================================================
# MODEL FEATURES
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
    "Sector",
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
        "\nLoading model and financial data..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    df = pd.read_csv(
        DATA_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    df = (
        df
        .sort_values(
            ["company", "year"]
        )
        .reset_index(drop=True)
    )

    reference_values = (
        validation[
            NUMERIC_FEATURES
        ]
        .median(
            numeric_only=True
        )
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Companies: "
        f"{df['company'].nunique():,}"
    )

    return (
        model,
        df,
        reference_values,
    )


# ============================================================
# RISK LEVEL
# ============================================================

def risk_level(score):

    if score < 20:
        return "LOW"

    elif score < 40:
        return "MODERATE"

    elif score < 70:
        return "HIGH"

    else:
        return "VERY HIGH"


# ============================================================
# SAFE NUMBER CONVERSION
# ============================================================

def safe_value(value):

    if pd.isna(value):
        return None

    return round(
        float(value),
        3,
    )


# ============================================================
# RULE-BASED RISK FACTORS
# ============================================================

def generate_risk_factors(row):

    factors = []

    # Return on Assets
    roa = row.get(
        "return_on_assets"
    )

    if pd.notna(roa):

        if roa < 0:

            factors.append(
                "Negative return on assets indicates "
                "weak profitability relative to assets."
            )

        elif roa < 0.02:

            factors.append(
                "Return on assets is relatively weak."
            )

    # Interest Coverage
    interest = row.get(
        "interest_coverage"
    )

    if pd.notna(interest):

        if interest < 1:

            factors.append(
                "Operating profit is insufficient to "
                "comfortably cover interest expense."
            )

        elif interest < 1.5:

            factors.append(
                "Interest coverage indicates limited "
                "debt-servicing capacity."
            )

    # Debt-to-Equity
    debt_equity = row.get(
        "debt_to_equity"
    )

    if pd.notna(debt_equity):

        if debt_equity > 2:

            factors.append(
                "Debt-to-equity is high, indicating "
                "elevated financial leverage."
            )

        elif debt_equity > 1:

            factors.append(
                "Debt levels are elevated relative "
                "to shareholder equity."
            )

    # Operating Cash Flow
    cashflow_assets = row.get(
        "operating_cashflow_to_assets"
    )

    if pd.notna(cashflow_assets):

        if cashflow_assets < 0:

            factors.append(
                "Operating cash flow is negative "
                "relative to the asset base."
            )

        elif cashflow_assets < 0.03:

            factors.append(
                "Operating cash generation is weak "
                "relative to total assets."
            )

    # Net Profit Margin
    profit_margin = row.get(
        "net_profit_margin"
    )

    if pd.notna(profit_margin):

        if profit_margin < 0:

            factors.append(
                "The company is operating with a "
                "negative net profit margin."
            )

        elif profit_margin < 0.03:

            factors.append(
                "Net profit margin is relatively thin."
            )

    # ROCE
    roce = row.get(
        "ROCE %"
    )

    if (
        pd.notna(roce)
        and roce < 8
    ):

        factors.append(
            "Return on capital employed is relatively low."
        )

    # Sales Growth
    sales_growth = row.get(
        "sales_growth"
    )

    if (
        pd.notna(sales_growth)
        and sales_growth < -0.10
    ):

        factors.append(
            "Sales declined by more than 10% "
            "from the previous year."
        )

    # Debt Growth
    debt_growth = row.get(
        "debt_growth"
    )

    if (
        pd.notna(debt_growth)
        and debt_growth > 0.30
    ):

        factors.append(
            "Borrowings increased by more than 30% "
            "from the previous year."
        )

    if not factors:

        factors.append(
            "No major rule-based financial warning "
            "signals were identified."
        )

    return factors[:5]


# ============================================================
# FINANCIAL STRENGTHS
# ============================================================

def generate_strengths(row):

    strengths = []

    roa = row.get(
        "return_on_assets"
    )

    if (
        pd.notna(roa)
        and roa >= 0.08
    ):

        strengths.append(
            "Strong return on assets."
        )

    interest = row.get(
        "interest_coverage"
    )

    if (
        pd.notna(interest)
        and interest >= 5
    ):

        strengths.append(
            "Strong interest coverage."
        )

    debt_equity = row.get(
        "debt_to_equity"
    )

    if (
        pd.notna(debt_equity)
        and debt_equity <= 0.5
    ):

        strengths.append(
            "Relatively low financial leverage."
        )

    cashflow = row.get(
        "operating_cashflow_to_assets"
    )

    if (
        pd.notna(cashflow)
        and cashflow >= 0.10
    ):

        strengths.append(
            "Strong operating cash generation "
            "relative to assets."
        )

    roce = row.get(
        "ROCE %"
    )

    if (
        pd.notna(roce)
        and roce >= 15
    ):

        strengths.append(
            "Healthy return on capital employed."
        )

    return strengths[:5]


# ============================================================
# ANALYZE COMPANY
# ============================================================

def analyze_company(
    company_name,
    model,
    df,
):

    company_data = df[
        df["company"]
        .str.lower()
        == company_name.lower()
    ].copy()

    if company_data.empty:

        return {
            "error": "Company not found."
        }

    latest = (
        company_data
        .sort_values("year")
        .iloc[-1]
    )

    X = pd.DataFrame(
        [latest[FEATURES]]
    )

    probability = (
        model.predict_proba(X)[0, 1]
    )

    score = round(
        probability * 100,
        2,
    )

    return {

        "company":
            str(
                latest["company"]
            ),

        "year":
            int(
                latest["year"]
            ),

        "sector":
            str(
                latest["Sector"]
            ),

        "risk_score":
            score,

        "risk_level":
            risk_level(score),

        "financial_metrics": {

            "return_on_assets":
                safe_value(
                    latest[
                        "return_on_assets"
                    ]
                ),

            "interest_coverage":
                safe_value(
                    latest[
                        "interest_coverage"
                    ]
                ),

            "debt_to_equity":
                safe_value(
                    latest[
                        "debt_to_equity"
                    ]
                ),

            "net_profit_margin":
                safe_value(
                    latest[
                        "net_profit_margin"
                    ]
                ),

            "operating_margin":
                safe_value(
                    latest[
                        "operating_margin"
                    ]
                ),

            "operating_cashflow_to_assets":
                safe_value(
                    latest[
                        "operating_cashflow_to_assets"
                    ]
                ),

            "roce":
                safe_value(
                    latest[
                        "ROCE %"
                    ]
                ),

            "sales_growth":
                safe_value(
                    latest[
                        "sales_growth"
                    ]
                ),

            "profit_growth":
                safe_value(
                    latest[
                        "profit_growth"
                    ]
                ),

            "debt_growth":
                safe_value(
                    latest[
                        "debt_growth"
                    ]
                ),
        },

        "risk_factors":
            generate_risk_factors(
                latest
            ),

        "strengths":
            generate_strengths(
                latest
            ),
    }


# ============================================================
# COMPANY SEARCH
# ============================================================

def search_companies(
    query,
    df,
    limit=10,
):

    matches = (
        df[
            df["company"]
            .str.contains(
                query,
                case=False,
                na=False,
            )
        ]["company"]
        .drop_duplicates()
        .head(limit)
        .tolist()
    )

    return matches


# ============================================================
# PRINT ML EXPLANATION
# ============================================================

def print_ml_explanation(
    company_name,
    model,
    df,
    reference_values,
):

    local_result = explain_company(
        company_name,
        model,
        df,
        reference_values,
    )

    if local_result is None:

        print(
            "\nML explanation could not be generated."
        )

        return

    (
        latest,
        probability,
        explanation,
    ) = local_result

    meaningful = explanation[
        explanation[
            "risk_effect_points"
        ].abs() >= 0.05
    ].copy()

    risk_increasing = (
        meaningful[
            meaningful[
                "risk_effect"
            ] > 0
        ]
        .sort_values(
            "absolute_effect",
            ascending=False,
        )
        .head(5)
    )

    risk_reducing = (
        meaningful[
            meaningful[
                "risk_effect"
            ] < 0
        ]
        .sort_values(
            "absolute_effect",
            ascending=False,
        )
        .head(5)
    )

    print(
        "\n========== ML EXPLANATION =========="
    )

    print(
        "\nFactors increasing predicted risk:"
    )

    if risk_increasing.empty:

        print(
            "- No meaningful risk-increasing "
            "factors identified."
        )

    else:

        for _, row in (
            risk_increasing.iterrows()
        ):

            print(
                f"- {row['feature']}: "
                f"+{row['risk_effect_points']:.2f} "
                f"risk points"
            )

            print(
                f"  Company value: "
                f"{row['company_value']:.4f}"
            )

            print(
                f"  Reference value: "
                f"{row['reference_value']:.4f}"
            )

    print(
        "\nFactors reducing predicted risk:"
    )

    if risk_reducing.empty:

        print(
            "- No meaningful risk-reducing "
            "factors identified."
        )

    else:

        for _, row in (
            risk_reducing.iterrows()
        ):

            print(
                f"- {row['feature']}: "
                f"{row['risk_effect_points']:.2f} "
                f"risk points"
            )

            print(
                f"  Company value: "
                f"{row['company_value']:.4f}"
            )

            print(
                f"  Reference value: "
                f"{row['reference_value']:.4f}"
            )

    print(
        "\nNote: These are local sensitivity "
        "effects, not causal effects."
    )


# ============================================================
# PRINT FINANCIAL REPORT
# ============================================================

def print_financial_report(
    result
):

    print(
        "\n========== FINANCIAL RISK REPORT =========="
    )

    print(
        f"\nCompany: {result['company']}"
    )

    print(
        f"Financial Year: {result['year']}"
    )

    print(
        f"Sector: {result['sector']}"
    )

    print(
        f"\nRisk Score: "
        f"{result['risk_score']} / 100"
    )

    print(
        f"Risk Level: "
        f"{result['risk_level']}"
    )

    print(
        "\n========== FINANCIAL METRICS =========="
    )

    for key, value in (
        result[
            "financial_metrics"
        ].items()
    ):

        print(
            f"{key}: {value}"
        )

    print(
        "\n========== KEY RISK FACTORS =========="
    )

    for factor in (
        result[
            "risk_factors"
        ]
    ):

        print(
            f"- {factor}"
        )

    print(
        "\n========== FINANCIAL STRENGTHS =========="
    )

    if result["strengths"]:

        for strength in (
            result[
                "strengths"
            ]
        ):

            print(
                f"- {strength}"
            )

    else:

        print(
            "- No major financial strengths "
            "identified by the current rules."
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    (
        model,
        df,
        reference_values,
    ) = load_resources()

    print(
        "\n=========================================="
    )

    print(
        "     FINANCIAL RISK INTELLIGENCE"
    )

    print(
        "=========================================="
    )

    query = input(
        "\nSearch company: "
    ).strip()

    if not query:

        print(
            "\nPlease enter a company name."
        )

        return

    matches = search_companies(
        query,
        df,
    )

    if not matches:

        print(
            "\nNo companies found."
        )

        return

    print(
        "\nMatches:"
    )

    for i, company in enumerate(
        matches,
        start=1,
    ):

        print(
            f"{i}. {company}"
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
        IndexError,
    ):

        print(
            "\nInvalid selection."
        )

        return

    result = analyze_company(
        company_name,
        model,
        df,
    )

    if "error" in result:

        print(
            f"\n{result['error']}"
        )

        return

    print_financial_report(
        result
    )

    print_ml_explanation(
        company_name,
        model,
        df,
        reference_values,
    )

    print(
        "\n=========================================="
    )

    print(
        "Financial intelligence analysis completed!"
    )

    print(
        "=========================================="
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()