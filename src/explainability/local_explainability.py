from pathlib import Path

import joblib
import pandas as pd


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

FEATURES = NUMERIC_FEATURES + ["Sector"]


def load_resources():

    print("\nLoading resources...")

    model = joblib.load(MODEL_PATH)

    data = pd.read_csv(DATA_PATH)

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    data = data.sort_values(
        ["company", "year"]
    )

    reference_values = (
        validation[NUMERIC_FEATURES]
        .median(numeric_only=True)
    )

    print(
        f"Companies available: "
        f"{data['company'].nunique():,}"
    )

    return (
        model,
        data,
        reference_values
    )


def search_companies(
    query,
    data,
    limit=10
):

    matches = (
        data[
            data["company"]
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


def explain_company(
    company_name,
    model,
    data,
    reference_values
):

    company_data = data[
        data["company"].str.lower()
        == company_name.lower()
    ].copy()

    if company_data.empty:
        return None

    latest = (
        company_data
        .sort_values("year")
        .iloc[-1]
    )

    original = pd.DataFrame(
        [latest[FEATURES]]
    )

    original_probability = (
        model.predict_proba(
            original
        )[0, 1]
    )

    explanations = []

    for feature in NUMERIC_FEATURES:

        current_value = latest[feature]

        reference_value = (
            reference_values[feature]
        )

        if (
            pd.isna(current_value)
            or pd.isna(reference_value)
        ):
            continue

        modified = original.copy()

        modified[feature] = (
            reference_value
        )

        modified_probability = (
            model.predict_proba(
                modified
            )[0, 1]
        )

        contribution = (
            original_probability
            - modified_probability
        )

        explanations.append({
            "feature": feature,

            "company_value":
                float(current_value),

            "reference_value":
                float(reference_value),

            "risk_effect":
                contribution,

            "risk_effect_points":
                contribution * 100
        })

    explanation_df = pd.DataFrame(
        explanations
    )

    explanation_df[
        "absolute_effect"
    ] = (
        explanation_df[
            "risk_effect"
        ].abs()
    )

    explanation_df = (
        explanation_df
        .sort_values(
            "absolute_effect",
            ascending=False
        )
        .reset_index(drop=True)
    )

    return (
        latest,
        original_probability,
        explanation_df
    )


def print_report(
    latest,
    probability,
    explanation
):

    print(
        "\n========== LOCAL ML EXPLANATION =========="
    )

    print(
        f"\nCompany: {latest['company']}"
    )

    print(
        f"Year: {int(latest['year'])}"
    )

    print(
        f"Sector: {latest['Sector']}"
    )

    print(
        f"\nML Risk Score: "
        f"{probability * 100:.2f} / 100"
    )

    risk_increasing = (
        explanation[
            explanation["risk_effect"] > 0
        ]
        .head(5)
    )

    risk_reducing = (
        explanation[
            explanation["risk_effect"] < 0
        ]
        .head(5)
    )

    print(
        "\n========== FACTORS PUSHING RISK HIGHER =========="
    )

    if risk_increasing.empty:

        print(
            "No strong risk-increasing "
            "factors identified."
        )

    else:

        for _, row in (
            risk_increasing.iterrows()
        ):

            print(
                f"\n{row['feature']}"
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
                f"  Estimated risk effect: "
                f"+{row['risk_effect_points']:.2f} points"
            )

    print(
        "\n========== FACTORS PUSHING RISK LOWER =========="
    )

    if risk_reducing.empty:

        print(
            "No strong risk-reducing "
            "factors identified."
        )

    else:

        for _, row in (
            risk_reducing.iterrows()
        ):

            print(
                f"\n{row['feature']}"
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
                f"  Estimated risk effect: "
                f"{row['risk_effect_points']:.2f} points"
            )

    print(
        "\n========== TOP EFFECTS OVERALL =========="
    )

    display = explanation[
        [
            "feature",
            "company_value",
            "reference_value",
            "risk_effect_points"
        ]
    ].head(10).copy()

    display[
        "company_value"
    ] = display[
        "company_value"
    ].round(4)

    display[
        "reference_value"
    ] = display[
        "reference_value"
    ].round(4)

    display[
        "risk_effect_points"
    ] = display[
        "risk_effect_points"
    ].round(2)

    print(
        display.to_string(
            index=False
        )
    )


def main():

    (
        model,
        data,
        reference_values
    ) = load_resources()

    query = input(
        "\nSearch company: "
    ).strip()

    matches = search_companies(
        query,
        data
    )

    if not matches:

        print("\nNo companies found.")
        return

    print("\nMatches:")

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

        company_name = matches[
            selection - 1
        ]

    except (
        ValueError,
        IndexError
    ):

        print(
            "\nInvalid selection."
        )

        return

    result = explain_company(
        company_name,
        model,
        data,
        reference_values
    )

    if result is None:

        print(
            "\nUnable to analyze company."
        )

        return

    (
        latest,
        probability,
        explanation
    ) = result

    print_report(
        latest,
        probability,
        explanation
    )

    print(
        "\nLocal explainability completed!"
    )


if __name__ == "__main__":
    main()