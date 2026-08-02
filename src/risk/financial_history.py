import pandas as pd


def get_company_financial_history(company_name, financial_df):
    """
    Returns year-wise financial statements for one company.
    """

    company = financial_df[
        financial_df["company"].str.lower()
        == company_name.lower()
    ].copy()

    if company.empty:
        return None

    company = company.sort_values("year")

    records = []

    for _, row in company.iterrows():

        records.append(
            {
                "year": int(row["year"]),

                "sales": float(row.get("Sales", 0)),

                "net_profit": float(row.get("Net Profit", 0)),

                "operating_cash_flow": float(
                    row.get("Cash from Operating Activity", 0)
                ),

                "total_debt": float(
                    row.get("Borrowings", 0)
                ),
            }
        )

    return records