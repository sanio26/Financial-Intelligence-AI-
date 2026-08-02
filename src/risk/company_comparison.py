import pandas as pd

from src.risk.risk_engine import (
    FEATURES,
    risk_level,
    safe_value,
)


# ============================================================
# METRICS USED FOR COMPANY COMPARISON
# ============================================================

COMPARISON_METRICS = [
    "return_on_assets",
    "ROCE %",
    "debt_to_equity",
    "interest_coverage",
    "net_profit_margin",
    "operating_margin",
    "sales_growth",
    "profit_growth",
    "operating_cashflow_to_assets",
]


# ============================================================
# GET LATEST COMPANY DATA
# ============================================================

def get_latest_company_data(company_name, df):

    company_data = df[
        df["company"].str.lower()
        == company_name.lower()
    ].copy()

    if company_data.empty:
        return None

    latest = (
        company_data
        .sort_values("year")
        .iloc[-1]
    )

    return latest


# ============================================================
# CALCULATE COMPANY RISK
# ============================================================

def calculate_company_risk(row, model):

    X = pd.DataFrame(
        [row[FEATURES]]
    )

    probability = model.predict_proba(X)[0, 1]

    score = round(
        float(probability) * 100,
        2,
    )

    return score


# ============================================================
# COMPARE COMPANIES
# ============================================================

def compare_companies(
    company_names,
    model,
    df,
):

    results = []
    not_found = []

    for company_name in company_names:

        latest = get_latest_company_data(
            company_name,
            df,
        )

        if latest is None:

            not_found.append(
                company_name
            )

            continue

        score = calculate_company_risk(
            latest,
            model,
        )

        metrics = {}

        for metric in COMPARISON_METRICS:

            metrics[metric] = safe_value(
                latest.get(metric)
            )

        results.append(
            {
                "company": str(
                    latest["company"]
                ),

                "year": int(
                    latest["year"]
                ),

                "sector": str(
                    latest["Sector"]
                ),

                "risk_score": score,

                "risk_level": risk_level(
                    score
                ),

                "metrics": metrics,
            }
        )

    # Highest risk first
    results = sorted(
        results,
        key=lambda x: x["risk_score"],
        reverse=True,
    )

    return {
        "companies": results,
        "not_found": not_found,
    }