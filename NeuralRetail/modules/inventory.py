"""
modules/inventory.py
Inventory / Demand Analysis for NeuralRetail
Compatible: Python 3.10+ | pandas 2.x/3.x
"""

import pandas as pd
import numpy as np


def get_product_demand(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute total quantity sold and revenue per product.
    Classifies each product as Fast / Medium / Slow mover.
    """
    n_months = max(df["YearMonth"].nunique(), 1)

    prod = (
        df.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            TotalQty    =("Quantity",  "sum"),
            TotalRevenue=("Revenue",   "sum"),
            OrderCount  =("InvoiceNo", "nunique"),
        )
    )

    prod["AvgMonthlyQty"] = (prod["TotalQty"] / n_months).round(1)
    prod["TotalRevenue"]  = prod["TotalRevenue"].round(2)
    prod = prod.sort_values("TotalQty", ascending=False).reset_index(drop=True)

    # Classify movers using percentile thresholds
    q66 = float(prod["TotalQty"].quantile(0.66))
    q33 = float(prod["TotalQty"].quantile(0.33))

    def _categorise(qty):
        if qty >= q66:
            return "🚀 Fast Mover"
        elif qty <= q33:
            return "🐢 Slow Mover"
        return "📦 Medium Mover"

    prod["Category"] = prod["TotalQty"].apply(_categorise)
    return prod


def get_monthly_demand(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """
    Monthly demand for the top N products by total quantity.
    Returns a long-format DataFrame suitable for line charts.
    """
    top_codes = (
        df.groupby("StockCode")["Quantity"]
        .sum()
        .nlargest(top_n)
        .index
        .tolist()
    )

    monthly = (
        df[df["StockCode"].isin(top_codes)]
        .groupby(["YearMonth", "Description"], as_index=False)["Quantity"]
        .sum()
    )
    return monthly.sort_values("YearMonth")
