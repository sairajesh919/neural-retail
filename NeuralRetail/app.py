"""
app.py  –  NeuralRetail: Smart Retail Analytics System
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from modules.data_loader  import load_and_clean_data, get_data_summary
from modules.rfm_analysis import compute_rfm, get_segment_summary, SEGMENT_COLORS, SEGMENT_ORDER
from modules.forecasting  import run_forecast
from modules.churn_model  import train_churn_model
from modules.inventory    import get_product_demand, get_monthly_demand
from modules import charts

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuralRetail",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f172a !important;
}
[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] .stRadio label {
    color: #cbd5e1 !important;
    font-size: 0.95rem;
    padding: 6px 0;
}

/* KPI Cards */
.kpi-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    height: 110px;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #0f172a;
    line-height: 1.1;
}
.kpi-sub {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 4px;
}

/* Section headers */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #1e293b;
    padding: 4px 0 12px 0;
    border-bottom: 2px solid #1a73e8;
    margin-bottom: 16px;
}

/* Metric badges */
.badge-good  { background:#dcfce7; color:#166534; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }
.badge-warn  { background:#fef9c3; color:#713f12; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }
.badge-bad   { background:#fee2e2; color:#991b1b; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }

/* Segment pills */
.pill {
    display:inline-block;
    padding:3px 12px;
    border-radius:20px;
    font-size:0.82rem;
    font-weight:600;
    margin:2px;
}

/* Divider */
hr { border:none; border-top:1px solid #e2e8f0; margin:20px 0; }

/* Streamlit overrides */
[data-testid="stMetricValue"] { font-size: 1.6rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 24px 0'>
        <div style='font-size:1.5rem; font-weight:700; color:#f1f5f9'>🛍️ NeuralRetail</div>
        <div style='font-size:0.78rem; color:#64748b; margin-top:2px'>Smart Retail Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Sales Dashboard", "👥 Customer Dashboard", "📈 Forecast Dashboard", "📦 Inventory Dashboard"],
        label_visibility="collapsed",
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.8rem; color:#475569; font-weight:600'>DATA SOURCE</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload Online Retail CSV/Excel",
        type=["csv", "xlsx", "xls"],
        help="Optional – uses built-in sample data if not uploaded",
    )
    if not uploaded:
        st.info("Using built-in sample data", icon="ℹ️")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:0.72rem; color:#475569'>Built with Streamlit · Scikit-Learn · Prophet</div>",
        unsafe_allow_html=True,
    )


# ── Load data ─────────────────────────────────────────────────────────────────
with st.spinner("Loading & cleaning data…"):
    df = load_and_clean_data(uploaded)

if df is None or df.empty:
    st.error("Could not load data. Please upload a valid Online Retail file.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — SALES DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Sales Dashboard":
    st.markdown("## 📊 Sales Dashboard")

    summary = get_data_summary(df)
    total_rev    = df["Revenue"].sum()
    total_orders = df["InvoiceNo"].nunique()
    total_custs  = df["CustomerID"].nunique()
    avg_order    = total_rev / total_orders if total_orders else 0

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Total Revenue</div>
            <div class='kpi-value'>£{total_rev:,.0f}</div>
            <div class='kpi-sub'>{summary['date_range']}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Total Orders</div>
            <div class='kpi-value'>{total_orders:,}</div>
            <div class='kpi-sub'>Unique invoices</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Customers</div>
            <div class='kpi-value'>{total_custs:,}</div>
            <div class='kpi-sub'>{summary['unique_countries']} countries</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Avg Order Value</div>
            <div class='kpi-value'>£{avg_order:,.2f}</div>
            <div class='kpi-sub'>Per invoice</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Monthly trend + Countries
    col_l, col_r = st.columns([3, 2])
    with col_l:
        st.plotly_chart(charts.monthly_sales_chart(df), use_container_width=True)
    with col_r:
        st.plotly_chart(charts.top_countries_chart(df, 8), use_container_width=True)

    # Top products
    st.plotly_chart(charts.top_products_chart(df, 10), use_container_width=True)

    # Raw data expander
    with st.expander("📋 View Dataset Sample"):
        st.dataframe(df.head(200), use_container_width=True)
        st.caption(f"Showing 200 of {len(df):,} rows · {summary['unique_products']:,} products · {summary['unique_customers']:,} customers")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — CUSTOMER DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Customer Dashboard":
    st.markdown("## 👥 Customer Dashboard")

    with st.spinner("Computing RFM segments…"):
        rfm     = compute_rfm(df)
        summary = get_segment_summary(rfm, df)

    # Segment KPI pills
    st.markdown("<div class='section-header'>Customer Segments Overview</div>", unsafe_allow_html=True)
    seg_cols = st.columns(5)
    colors_bg = {
        "Champions":          "#dbeafe",
        "Loyal Customers":    "#dcfce7",
        "Potential Customers":"#fef9c3",
        "At Risk":            "#ffedd5",
        "Lost Customers":     "#fee2e2",
    }
    colors_txt = {
        "Champions":          "#1d4ed8",
        "Loyal Customers":    "#166534",
        "Potential Customers":"#713f12",
        "At Risk":            "#c2410c",
        "Lost Customers":     "#991b1b",
    }
    for i, seg in enumerate(SEGMENT_ORDER):
        row = summary[summary["Segment"] == seg]
        count = int(row["CustomerCount"].values[0]) if len(row) else 0
        rev   = float(row["TotalRevenue"].values[0]) if len(row) else 0
        with seg_cols[i]:
            st.markdown(f"""
            <div style='background:{colors_bg[seg]}; border-radius:12px; padding:16px; text-align:center'>
                <div style='font-size:1.4rem; font-weight:700; color:{colors_txt[seg]}'>{count}</div>
                <div style='font-size:0.72rem; font-weight:600; color:{colors_txt[seg]}; text-transform:uppercase; letter-spacing:.05em'>{seg}</div>
                <div style='font-size:0.78rem; color:#64748b; margin-top:4px'>£{rev:,.0f}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(charts.rfm_segment_pie(summary), use_container_width=True)
    with col_r:
        st.plotly_chart(charts.rfm_revenue_bar(summary), use_container_width=True)

    st.plotly_chart(charts.rfm_scatter(rfm), use_container_width=True)

    # Top customers table
    st.markdown("<div class='section-header'>Top 20 Customers by Spend</div>", unsafe_allow_html=True)
    top_custs = rfm.sort_values("Monetary", ascending=False).head(20)[
        ["CustomerID", "Recency", "Frequency", "Monetary", "Segment"]
    ].reset_index(drop=True)
    top_custs.index += 1
    top_custs["Monetary"] = top_custs["Monetary"].apply(lambda x: f"£{x:,.2f}")
    st.dataframe(top_custs, use_container_width=True)

    # Segment detail table
    with st.expander("📊 Segment Summary Table"):
        st.dataframe(summary.set_index("Segment"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — FORECAST DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Forecast Dashboard":
    st.markdown("## 📈 Forecast Dashboard")

    with st.spinner("Training forecasting model (this may take 20-40 seconds)…"):
        forecast_df, metrics, model_name = run_forecast(df, periods=30)

    # Model badge
    st.markdown(
        f"<span class='badge-good'>Model: {model_name}</span>&nbsp;"
        f"<span class='badge-warn'>MAE: £{metrics['MAE']:,}</span>&nbsp;"
        f"<span class='badge-warn'>RMSE: £{metrics['RMSE']:,}</span>&nbsp;"
        f"<span class='badge-good'>MAPE: {metrics['MAPE']}%</span>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # Forecast KPIs
    fore_only = forecast_df[forecast_df["Type"] == "Forecast"]
    pred_total = fore_only["Predicted"].sum()
    pred_daily = fore_only["Predicted"].mean()
    peak_day   = fore_only.loc[fore_only["Predicted"].idxmax(), "Date"].strftime("%b %d")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Predicted Revenue (30 days)</div>
            <div class='kpi-value'>£{pred_total:,.0f}</div>
            <div class='kpi-sub'>Next 30 days</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Avg Daily Revenue</div>
            <div class='kpi-value'>£{pred_daily:,.0f}</div>
            <div class='kpi-sub'>Forecasted average</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Peak Sales Day</div>
            <div class='kpi-value'>{peak_day}</div>
            <div class='kpi-sub'>Highest forecast</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(charts.forecast_chart(forecast_df), use_container_width=True)

    # Forecast table
    with st.expander("📋 Forecast Data Table"):
        disp = fore_only[["Date", "Predicted", "Lower", "Upper"]].copy()
        disp["Date"]      = disp["Date"].dt.strftime("%Y-%m-%d")
        disp["Predicted"] = disp["Predicted"].apply(lambda x: f"£{x:,.2f}")
        disp["Lower"]     = disp["Lower"].apply(lambda x: f"£{x:,.2f}")
        disp["Upper"]     = disp["Upper"].apply(lambda x: f"£{x:,.2f}")
        disp.columns = ["Date", "Predicted Revenue", "Lower Bound", "Upper Bound"]
        st.dataframe(disp.reset_index(drop=True), use_container_width=True)

    # Churn section inside Forecast page
    st.markdown("---")
    st.markdown("### 🔮 Churn Prediction (Random Forest)")
    with st.spinner("Training churn model…"):
        _, _, _, churn_metrics, churn_df, importances = train_churn_model(df)

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    for col, (metric, val) in zip([m1, m2, m3, m4], churn_metrics.items()):
        badge = "badge-good" if val >= 70 else ("badge-warn" if val >= 50 else "badge-bad")
        col.markdown(
            f"<div style='text-align:center'>"
            f"<div style='font-size:1.5rem;font-weight:700;color:#0f172a'>{val}%</div>"
            f"<span class='{badge}'>{metric}</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(charts.churn_distribution(churn_df), use_container_width=True)
    with col_r:
        st.plotly_chart(charts.feature_importance_chart(importances), use_container_width=True)

    # High-risk customers
    high_risk = (
        churn_df[churn_df["ChurnProb"] >= 0.7]
        .sort_values("ChurnProb", ascending=False)
        .head(20)[["CustomerID", "Recency", "Frequency", "Monetary", "ChurnProb"]]
        .reset_index(drop=True)
    )
    high_risk.index += 1
    high_risk["ChurnProb"] = (high_risk["ChurnProb"] * 100).round(1).astype(str) + "%"
    high_risk["Monetary"]  = high_risk["Monetary"].apply(lambda x: f"£{x:,.2f}")

    st.markdown("<div class='section-header'>⚠️ High-Risk Customers (Churn Prob ≥ 70%)</div>", unsafe_allow_html=True)
    if len(high_risk):
        st.dataframe(high_risk, use_container_width=True)
    else:
        st.success("No customers with churn probability ≥ 70% detected.", icon="✅")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — INVENTORY DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Inventory Dashboard":
    st.markdown("## 📦 Inventory Dashboard")

    prod_df   = get_product_demand(df)
    monthly_d = get_monthly_demand(df, top_n=8)

    # KPIs
    fast  = (prod_df["Category"].str.contains("Fast")).sum()
    slow  = (prod_df["Category"].str.contains("Slow")).sum()
    total = len(prod_df)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Total Products</div>
            <div class='kpi-value'>{total:,}</div>
            <div class='kpi-sub'>Unique SKUs</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Fast Movers</div>
            <div class='kpi-value' style='color:#16a34a'>{fast:,}</div>
            <div class='kpi-sub'>Top 33% by quantity</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='kpi-card'>
            <div class='kpi-label'>Slow Movers</div>
            <div class='kpi-value' style='color:#dc2626'>{slow:,}</div>
            <div class='kpi-sub'>Bottom 33% by quantity</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    st.plotly_chart(charts.product_demand_chart(prod_df, 15), use_container_width=True)
    st.plotly_chart(charts.monthly_demand_line(monthly_d), use_container_width=True)

    # Product table
    st.markdown("<div class='section-header'>Product Catalogue</div>", unsafe_allow_html=True)
    filter_cat = st.selectbox("Filter by category", ["All", "🚀 Fast Mover", "📦 Medium Mover", "🐢 Slow Mover"])
    disp = prod_df.copy() if filter_cat == "All" else prod_df[prod_df["Category"] == filter_cat].copy()
    disp["TotalRevenue"]  = disp["TotalRevenue"].apply(lambda x: f"£{x:,.2f}")
    disp["AvgMonthlyQty"] = disp["AvgMonthlyQty"].apply(lambda x: f"{x:,.1f}")
    st.dataframe(
        disp[["StockCode", "Description", "TotalQty", "TotalRevenue", "OrderCount", "AvgMonthlyQty", "Category"]].reset_index(drop=True),
        use_container_width=True,
    )
