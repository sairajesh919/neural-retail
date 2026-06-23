# 🛍️ NeuralRetail — Smart Retail Analytics System

> A lightweight, deployment-ready retail analytics platform powered by Python, Streamlit, and Scikit-Learn.

---

## 📌 Features

| Module | What it does |
|---|---|
| **Sales Dashboard** | KPI cards, monthly trends, top products & countries |
| **Customer Dashboard** | RFM segmentation, revenue by segment, scatter analysis |
| **Forecast Dashboard** | 30-day revenue forecast (Prophet / Exp. Smoothing) + Churn prediction |
| **Inventory Dashboard** | Fast/slow mover classification, monthly demand trends |

---

## 🚀 Quick Start (Local)

### 1. Clone / unzip the project
```bash
cd NeuralRetail
```

### 2. Create a virtual environment
```bash
python3.13 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** and loads with built-in sample data — no file upload required.

---

## 📂 Project Structure

```
NeuralRetail/
├── app.py                  # Main Streamlit dashboard (4 pages)
├── requirements.txt
├── README.md
└── modules/
    ├── __init__.py
    ├── data_loader.py      # Load, clean, feature-engineer
    ├── rfm_analysis.py     # RFM scoring & segmentation
    ├── forecasting.py      # Prophet / Exponential Smoothing
    ├── churn_model.py      # Random Forest churn predictor
    ├── inventory.py        # Demand classification
    └── charts.py           # All Plotly chart functions
```

---

## 📊 Dataset

Uses the **UCI Online Retail Dataset**.

Required columns: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`

Download from: https://archive.ics.uci.edu/ml/datasets/Online+Retail

Upload via the sidebar **or** let the app run on its built-in synthetic sample (600 customers, 10,000 transactions).

---

## ☁️ Deploy to Streamlit Cloud

1. Push the project folder to a **GitHub repo** (public or private)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy**

Streamlit Cloud automatically reads `requirements.txt` and installs dependencies.

> **Note:** Prophet installation on Streamlit Cloud requires `pystan` and may take 2–3 minutes on first deploy. If it times out, the app automatically falls back to Exponential Smoothing.

---

## 🧠 ML Models

### RFM Segmentation
- **Method:** Rule-based quintile scoring (R, F, M each 1–5)
- **Segments:** Champions · Loyal · Potential · At Risk · Lost
- No clustering required — fully interpretable

### Sales Forecasting
- **Primary:** Facebook Prophet (multiplicative seasonality)
- **Fallback:** Holt-Winters Exponential Smoothing
- **Horizon:** 30 days ahead
- **Metrics:** MAE, RMSE, MAPE

### Churn Prediction
- **Model:** Random Forest Classifier (150 trees, balanced class weights)
- **Features:** Recency, Frequency, Monetary, AvgBasket, UniqueProducts
- **Label:** Inactive ≥ 90 days = Churned
- **Metrics:** Accuracy, Precision, Recall, F1

### Inventory Analysis
- Rule-based: top/bottom 33% by quantity = Fast/Slow Mover
- Monthly demand trends for top 8 products

---

## ⚙️ Configuration

All thresholds are adjustable at the top of each module:

| Setting | File | Variable |
|---|---|---|
| Churn threshold | `modules/churn_model.py` | `inactive_days=90` |
| Forecast horizon | `modules/forecasting.py` | `periods=30` |
| Top products shown | `modules/inventory.py` | `top_n=8` |

---

## 📦 Dependencies

```
streamlit>=1.35.0
pandas==2.2.1
numpy==1.26.4
plotly==5.20.0
scikit-learn==1.4.1
prophet==1.1.5
openpyxl==3.1.2
```

---

## 🎓 Academic Use

Built as part of a B.Tech AI & ML curriculum project. Designed to demonstrate end-to-end ML pipeline skills: data engineering → modelling → deployment.

---

*NeuralRetail — Simple. Accurate. Deployable.*
