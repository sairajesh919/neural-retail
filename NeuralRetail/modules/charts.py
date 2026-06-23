"""
modules/charts.py
Reusable Plotly chart functions for NeuralRetail
Compatible: plotly 5.x / 6.x
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Brand palette ─────────────────────────────────────────────────────────────
BLUE     = "#1a73e8"
LIGHT_BG = "#f8fafc"
GRID_CLR = "#e2e8f0"
TEXT_CLR = "#1e293b"

SEGMENT_COLORS = {
    "Champions":           "#1a73e8",
    "Loyal Customers":     "#34a853",
    "Potential Customers": "#fbbc04",
    "At Risk":             "#ff6d00",
    "Lost Customers":      "#ea4335",
}


def _base_layout(fig, title: str = "", height: int = 400):
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT_CLR)),
        plot_bgcolor=LIGHT_BG,
        paper_bgcolor="white",
        font=dict(size=13, color=TEXT_CLR),
        height=height,
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor=GRID_CLR, showline=False),
        yaxis=dict(gridcolor=GRID_CLR, showline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ── Sales charts ──────────────────────────────────────────────────────────────

def monthly_sales_chart(df: pd.DataFrame):
    monthly = (
        df.groupby("YearMonth")["Revenue"]
        .sum()
        .reset_index()
        .sort_values("YearMonth")
    )
    fig = px.area(
        monthly, x="YearMonth", y="Revenue",
        color_discrete_sequence=[BLUE],
        labels={"Revenue": "Revenue (£)", "YearMonth": "Month"},
    )
    fig.update_traces(line_color=BLUE, fillcolor="rgba(26,115,232,0.12)")
    return _base_layout(fig, "Monthly Sales Trend", 380)


def top_products_chart(df: pd.DataFrame, n: int = 10):
    top = (
        df.groupby("Description")["Revenue"]
        .sum()
        .nlargest(n)
        .reset_index()
        .sort_values("Revenue")
    )
    fig = px.bar(
        top, y="Description", x="Revenue",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"Revenue": "Revenue (£)", "Description": ""},
    )
    fig.update_traces(marker_color=BLUE)
    return _base_layout(fig, f"Top {n} Products by Revenue", 420)


def top_countries_chart(df: pd.DataFrame, n: int = 10):
    top = (
        df.groupby("Country")["Revenue"]
        .sum()
        .nlargest(n)
        .reset_index()
    )
    colors = [BLUE if c == "United Kingdom" else "#93c4fd" for c in top["Country"]]
    fig = px.bar(
        top, x="Country", y="Revenue",
        color_discrete_sequence=[BLUE],
        labels={"Revenue": "Revenue (£)"},
    )
    fig.update_traces(marker_color=colors)
    return _base_layout(fig, f"Top {n} Countries by Revenue", 380)


# ── RFM charts ────────────────────────────────────────────────────────────────

def rfm_segment_pie(summary: pd.DataFrame):
    fig = px.pie(
        summary,
        names="Segment",
        values="CustomerCount",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hole=0.45,
    )
    fig.update_traces(textinfo="label+percent", pull=[0.03] * len(summary))
    fig.update_layout(
        plot_bgcolor=LIGHT_BG,
        paper_bgcolor="white",
        font=dict(size=13, color=TEXT_CLR),
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
        title=dict(text="Customer Segments", font=dict(size=16)),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def rfm_revenue_bar(summary: pd.DataFrame):
    fig = px.bar(
        summary.sort_values("TotalRevenue", ascending=True),
        x="TotalRevenue",
        y="Segment",
        orientation="h",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        labels={"TotalRevenue": "Revenue (£)", "Segment": ""},
    )
    fig.update_layout(showlegend=False)
    return _base_layout(fig, "Revenue by Segment", 380)


def rfm_scatter(rfm: pd.DataFrame):
    sample = rfm.sample(min(len(rfm), 600), random_state=42)
    fig = px.scatter(
        sample,
        x="Recency",
        y="Monetary",
        size="Frequency",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        opacity=0.7,
        labels={"Recency": "Recency (days)", "Monetary": "Total Spend (£)"},
        size_max=20,
    )
    return _base_layout(fig, "RFM Scatter: Recency vs Spend", 420)


# ── Forecast chart ────────────────────────────────────────────────────────────

def forecast_chart(forecast_df: pd.DataFrame):
    hist = forecast_df[forecast_df["Type"] == "Historical"]
    fore = forecast_df[forecast_df["Type"] == "Forecast"]

    fig = go.Figure()

    # Confidence band
    x_band = list(fore["Date"]) + list(fore["Date"])[::-1]
    y_band = list(fore["Upper"]) + list(fore["Lower"])[::-1]
    fig.add_trace(go.Scatter(
        x=x_band, y=y_band,
        fill="toself",
        fillcolor="rgba(26,115,232,0.12)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Interval",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=hist["Date"], y=hist["Predicted"],
        line=dict(color="#94a3b8", width=1.5),
        name="Historical (Fitted)",
    ))
    fig.add_trace(go.Scatter(
        x=fore["Date"], y=fore["Predicted"],
        line=dict(color=BLUE, width=2.5, dash="dot"),
        name="30-Day Forecast",
    ))

    fig.update_layout(
        plot_bgcolor=LIGHT_BG,
        paper_bgcolor="white",
        font=dict(size=13, color=TEXT_CLR),
        height=420,
        margin=dict(l=40, r=20, t=50, b=40),
        title=dict(text="Sales Forecast – Next 30 Days", font=dict(size=16)),
        xaxis=dict(gridcolor=GRID_CLR),
        yaxis=dict(gridcolor=GRID_CLR, title="Revenue (£)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ── Churn charts ──────────────────────────────────────────────────────────────

def churn_distribution(feature_df: pd.DataFrame):
    fig = px.histogram(
        feature_df,
        x="ChurnProb",
        nbins=30,
        color_discrete_sequence=[BLUE],
        labels={"ChurnProb": "Churn Probability", "count": "Customers"},
    )
    return _base_layout(fig, "Churn Probability Distribution", 360)


def feature_importance_chart(importances: dict):
    df = (
        pd.DataFrame(list(importances.items()), columns=["Feature", "Importance"])
        .sort_values("Importance")
    )
    fig = px.bar(
        df, y="Feature", x="Importance",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"Importance": "Feature Importance", "Feature": ""},
    )
    fig.update_traces(marker_color=BLUE)
    return _base_layout(fig, "Feature Importance (Random Forest)", 340)


# ── Inventory charts ──────────────────────────────────────────────────────────

def product_demand_chart(prod_df: pd.DataFrame, n: int = 15):
    top = prod_df.head(n).sort_values("TotalQty").copy()
    color_map = {"🚀 Fast Mover": "#ea4335", "📦 Medium Mover": "#fbbc04", "🐢 Slow Mover": "#94a3b8"}
    colors = [color_map.get(c, BLUE) for c in top["Category"]]
    fig = px.bar(
        top, y="Description", x="TotalQty",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"TotalQty": "Total Qty Sold", "Description": ""},
    )
    fig.update_traces(marker_color=colors)
    return _base_layout(fig, "Product Demand Ranking (Top 15)", 480)


def monthly_demand_line(monthly_df: pd.DataFrame):
    fig = px.line(
        monthly_df,
        x="YearMonth",
        y="Quantity",
        color="Description",
        markers=True,
        labels={"Quantity": "Qty Sold", "YearMonth": "Month", "Description": "Product"},
    )
    fig.update_layout(
        plot_bgcolor=LIGHT_BG,
        paper_bgcolor="white",
        font=dict(size=12, color=TEXT_CLR),
        height=420,
        margin=dict(l=40, r=20, t=50, b=40),
        title=dict(text="Monthly Demand – Top Products", font=dict(size=16)),
        xaxis=dict(gridcolor=GRID_CLR),
        yaxis=dict(gridcolor=GRID_CLR),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    )
    return fig
