from contextlib import asynccontextmanager
from urllib.parse import unquote

import joblib
import pandas as pd
from src.risk.financial_history import (
    get_company_financial_history,
)

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
)

from fastapi.middleware.cors import CORSMiddleware

from src.risk.risk_engine import (
    MODEL_PATH,
    DATA_PATH,
    VALIDATION_PATH,
    NUMERIC_FEATURES,
    analyze_company,
    search_companies,
)

from src.risk.historical_risk import (
    calculate_historical_risk,
    detect_risk_trend,
    calculate_statistics,
)

from src.explainability.local_explainability import (
    explain_company,
)

# NEW: Step 29 company comparison
from src.risk.company_comparison import (
    compare_companies,
)


# ============================================================
# GLOBAL RESOURCES
# ============================================================

model = None
financial_df = None
reference_values = None


# ============================================================
# APPLICATION STARTUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global model
    global financial_df
    global reference_values

    print("\n==========================================")
    print("Loading Financial Intelligence AI...")
    print("==========================================")

    # Load ML model
    model = joblib.load(MODEL_PATH)

    # Load financial data
    financial_df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    financial_df = (
        financial_df
        .sort_values(["company", "year"])
        .reset_index(drop=True)
    )

    # Load validation data
    validation_df = pd.read_csv(
        VALIDATION_PATH,
        low_memory=False,
    )

    # Reference values for explainability
    reference_values = (
        validation_df[NUMERIC_FEATURES]
        .median(numeric_only=True)
    )

    print(
        f"\nLoaded {len(financial_df):,} "
        f"financial records."
    )

    print(
        f"Loaded "
        f"{financial_df['company'].nunique():,} "
        f"companies."
    )

    print("ML model loaded successfully.")
    print("Explainability reference values loaded.")

    print("\nFinancial Intelligence API ready!")
    print("==========================================\n")

    yield

    print(
        "\nFinancial Intelligence API shutting down."
    )


# ============================================================
# CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Financial Intelligence AI API",

    description=(
        "Machine-learning powered financial risk "
        "intelligence and company analysis platform."
    ),

    version="1.1.0",

    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=False,

    allow_methods=["*"],

    allow_headers=["*"],
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():

    return {
        "name": "Financial Intelligence AI",
        "version": "1.1.0",
        "status": "running",

        "description": (
            "ML-powered financial risk "
            "intelligence API"
        ),

        "features": [
            "Financial risk prediction",
            "Financial strengths and warnings",
            "Historical risk analysis",
            "ML explainability",
            "Company comparison",
        ],
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    if model is None or financial_df is None:

        raise HTTPException(
            status_code=503,
            detail="ML resources are not loaded.",
        )

    return {
        "status": "healthy",

        "model_loaded": True,

        "data_loaded": True,

        "explainability_loaded":
            reference_values is not None,

        "rows":
            len(financial_df),

        "companies":
            int(
                financial_df[
                    "company"
                ].nunique()
            ),
    }


# ============================================================
# COMPANY SEARCH
# ============================================================

@app.get("/companies/search")
def company_search(

    q: str = Query(
        ...,
        min_length=1,
        description="Enter part of a company name",
    ),

    limit: int = Query(
        10,
        ge=1,
        le=50,
    ),
):

    matches = search_companies(
        q,
        financial_df,
        limit=limit,
    )

    return {
        "query": q,
        "count": len(matches),
        "companies": matches,
    }


# ============================================================
# STEP 29 — COMPANY COMPARISON
# ============================================================

@app.get("/companies/compare")
def company_comparison(

    companies: str = Query(
        ...,
        description=(
            "Comma-separated company names. "
            "Example: 20 Microns Ltd,"
            "Hindustan Copper Ltd,"
            "Sharp India Ltd"
        ),
    ),
):

    # Convert:
    #
    # "20 Microns Ltd,Hindustan Copper Ltd"
    #
    # into:
    #
    # [
    #   "20 Microns Ltd",
    #   "Hindustan Copper Ltd"
    # ]

    company_names = [
        name.strip()
        for name in companies.split(",")
        if name.strip()
    ]

    # Require at least two companies
    if len(company_names) < 2:

        raise HTTPException(
            status_code=400,

            detail=(
                "Please provide at least "
                "two companies to compare."
            ),
        )

    # Limit comparison size
    if len(company_names) > 5:

        raise HTTPException(
            status_code=400,

            detail=(
                "A maximum of 5 companies "
                "can be compared at once."
            ),
        )

    result = compare_companies(
        company_names,
        model,
        financial_df,
    )

    # None of the requested companies exist
    if not result["companies"]:

        raise HTTPException(
            status_code=404,

            detail=(
                "None of the requested "
                "companies were found."
            ),
        )

    return {
        "comparison_count":
            len(result["companies"]),

        "requested_count":
            len(company_names),

        "companies":
            result["companies"],

        "not_found":
            result["not_found"],
    }


# ============================================================
# COMPANY RISK REPORT
# ============================================================

@app.get(
    "/companies/{company_name}/risk"
)
def company_risk(
    company_name: str,
):

    company_name = unquote(
        company_name
    )

    result = analyze_company(
        company_name,
        model,
        financial_df,
    )

    if "error" in result:

        raise HTTPException(
            status_code=404,
            detail=result["error"],
        )

    return result


# ============================================================
# COMPANY HISTORICAL RISK
# ============================================================

@app.get(
    "/companies/{company_name}/history"
)
def company_history(
    company_name: str,
):

    company_name = unquote(
        company_name
    )

    history = calculate_historical_risk(
        company_name,
        model,
        financial_df,
    )

    if history is None or history.empty:

        raise HTTPException(
            status_code=404,

            detail=(
                "Company history not found."
            ),
        )

    trend = detect_risk_trend(
        history
    )

    statistics = calculate_statistics(
        history
    )

    records = []

    for _, row in history.iterrows():

        records.append(
            {
                "year":
                    int(row["year"]),

                "risk_score":
                    round(
                        float(
                            row["risk_score"]
                        ),
                        2,
                    ),

                "risk_level":
                    str(
                        row["risk_level"]
                    ),
            }
        )

    return {
        "company":
            str(
                history.iloc[-1][
                    "company"
                ]
            ),

        "sector":
            str(
                history.iloc[-1][
                    "Sector"
                ]
            ),

        "trend":
            trend,

        "statistics":
            statistics,

        "history":
            records,
    }
@app.get(
    "/companies/{company_name}/financials"
)
def company_financials(
    company_name: str,
):

    company_name = unquote(company_name)

    history = get_company_financial_history(
        company_name,
        financial_df,
    )

    if history is None:

        raise HTTPException(
            status_code=404,
            detail="Financial history not found.",
        )

    return {
        "company": company_name,
        "history": history,
    }


# ============================================================
# COMPANY ML EXPLANATION
# ============================================================

@app.get(
    "/companies/{company_name}/explanation"
)
def company_explanation(
    company_name: str,
):

    company_name = unquote(
        company_name
    )

    local_result = explain_company(
        company_name,
        model,
        financial_df,
        reference_values,
    )

    if local_result is None:

        raise HTTPException(
            status_code=404,

            detail=(
                "Company explanation "
                "could not be generated."
            ),
        )

    (
        latest,
        probability,
        explanation,
    ) = local_result

    # Remove tiny effects
    meaningful = explanation[
        explanation[
            "risk_effect_points"
        ].abs() >= 0.05
    ].copy()

    # Risk increasing
    increasing = (
        meaningful[
            meaningful["risk_effect"] > 0
        ]
        .sort_values(
            "absolute_effect",
            ascending=False,
        )
        .head(5)
    )

    # Risk reducing
    reducing = (
        meaningful[
            meaningful["risk_effect"] < 0
        ]
        .sort_values(
            "absolute_effect",
            ascending=False,
        )
        .head(5)
    )


    # ========================================================
    # CONVERT EXPLANATION TO JSON
    # ========================================================

    def convert_factors(
        factor_df
    ):

        factors = []

        for _, row in factor_df.iterrows():

            company_value = row[
                "company_value"
            ]

            reference_value = row[
                "reference_value"
            ]

            risk_effect = row[
                "risk_effect_points"
            ]

            if pd.isna(company_value):
                company_value_json = None
            else:
                company_value_json = round(
                    float(company_value),
                    4,
                )

            if pd.isna(reference_value):
                reference_value_json = None
            else:
                reference_value_json = round(
                    float(reference_value),
                    4,
                )

            if pd.isna(risk_effect):
                risk_effect_json = None
            else:
                risk_effect_json = round(
                    float(risk_effect),
                    2,
                )

            factors.append(
                {
                    "feature":
                        str(row["feature"]),

                    "company_value":
                        company_value_json,

                    "reference_value":
                        reference_value_json,

                    "risk_effect_points":
                        risk_effect_json,
                }
            )

        return factors


    return {
        "company":
            str(latest["company"]),

        "year":
            int(latest["year"]),

        "sector":
            str(latest["Sector"]),

        "risk_score":
            round(
                float(probability) * 100,
                2,
            ),

        "risk_increasing_factors":
            convert_factors(
                increasing
            ),

        "risk_reducing_factors":
            convert_factors(
                reducing
            ),

        "explanation_note":
            (
                "These values represent local "
                "model-sensitivity effects and "
                "should not be interpreted as "
                "causal financial effects."
            ),
    }
