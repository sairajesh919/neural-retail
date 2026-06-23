"""
modules/rfm_analysis.py
RFM Customer Segmentation for NeuralRetail
Compatible: Python 3.10+ | pandas 2.x/3.x
"""

import pandas as pd
import numpy as np


# ── Robust scoring helper ─────────────────────────────────────────────────────

def _score_series(series: pd.Series, n_bins: int = 5, ascending: bool = True) -> pd.Series:
    """
    Score a numeric series into 1..n_bins bands using percentile rank.
    Works correctly with pandas 2.x and 3.x regardless of duplicate values.
    ascending=True  → higher value → higher score
    ascending=False → lower  value → higher score  (used for Recency)
    """
    pct    = series.rank(pct=True, method="average")
    scores = np.ceil(pct * n_bins).clip(1, n_bins).astype(int)
    if not ascending:
        scores = n_bins + 1 - scores
    return pd.Series(scores.values, index=series.index)


# ── Core RFM computation ──────────────────────────────────────────────────────

def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Recency, Frequency, Monetary for each customer.
    Snapshot date = max InvoiceDate + 1 day.
    """
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase=("InvoiceDate", "max"),
            Frequency   =("InvoiceNo",   "nunique"),
            Monetary    =("Revenue",      "sum"),
        )
    )

    rfm["Recency"]  = (snapshot_date - rfm["LastPurchase"]).dt.days
    rfm["Monetary"] = rfm["Monetary"].round(2)
    rfm = rfm.drop(columns=["LastPurchase"])

    # Scores: lower Recency = better (ascending=False)
    rfm["R_Score"] = _score_series(rfm["Recency"],   n_bins=5, ascending=False)
    rfm["F_Score"] = _score_series(rfm["Frequency"], n_bins=5, ascending=True)
    rfm["M_Score"] = _score_series(rfm["Monetary"],  n_bins=5, ascending=True)

    rfm["RFM_Score"] = rfm["R_Score"] * 100 + rfm["F_Score"] * 10 + rfm["M_Score"]
    rfm["Segment"]   = rfm.apply(_assign_segment, axis=1)
    return rfm


def _assign_segment(row) -> str:
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])

    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    elif r >= 3 and f >= 3:
        return "Loyal Customers"
    elif r >= 3 and f <= 2:
        return "Potential Customers"
    elif r <= 2 and f >= 3:
        return "At Risk"
    else:
        return "Lost Customers"


def get_segment_summary(rfm: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Merge segment info with revenue contribution."""
    cust_revenue = (
        df.groupby("CustomerID", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "TotalRevenue"})
    )

    merged = rfm.merge(cust_revenue, on="CustomerID", how="left")

    summary = (
        merged.groupby("Segment", as_index=False)
        .agg(
            CustomerCount=("CustomerID",  "count"),
            TotalRevenue =("TotalRevenue","sum"),
            AvgRecency   =("Recency",     "mean"),
            AvgFrequency =("Frequency",   "mean"),
            AvgMonetary  =("Monetary",    "mean"),
        )
    )
    total_rev = summary["TotalRevenue"].sum()
    summary["RevenueShare"] = (summary["TotalRevenue"] / total_rev * 100).round(1)
    summary["TotalRevenue"] = summary["TotalRevenue"].round(2)
    summary["AvgRecency"]   = summary["AvgRecency"].round(0).astype(int)
    summary["AvgFrequency"] = summary["AvgFrequency"].round(1)
    summary["AvgMonetary"]  = summary["AvgMonetary"].round(2)
    return summary


# ── Display constants ─────────────────────────────────────────────────────────

SEGMENT_COLORS = {
    "Champions":           "#1a73e8",
    "Loyal Customers":     "#34a853",
    "Potential Customers": "#fbbc04",
    "At Risk":             "#ff6d00",
    "Lost Customers":      "#ea4335",
}

SEGMENT_ORDER = [
    "Champions", "Loyal Customers", "Potential Customers", "At Risk", "Lost Customers"
]
