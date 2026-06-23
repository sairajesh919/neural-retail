"""
modules/data_loader.py
Data loading and preprocessing for NeuralRetail
Compatible: Python 3.10+ | pandas 2.x/3.x | numpy 1.x/2.x
"""

import pandas as pd
import numpy as np
import streamlit as st


@st.cache_data
def load_and_clean_data(uploaded_file=None):
    """
    Load and clean the Online Retail dataset.
    Returns a cleaned DataFrame.
    """
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file, encoding="ISO-8859-1")
            else:
                df = pd.read_excel(uploaded_file)
        except Exception as e:
            st.error(f"Error reading file: {e}")
            return None
    else:
        df = generate_sample_data()

    return clean_data(df)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning steps to the dataset."""
    # Standardise column names
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Convert InvoiceDate to datetime (no deprecated infer_datetime_format)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # Remove null CustomerIDs
    df = df.dropna(subset=["CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(float).astype(int).astype(str)

    # Remove duplicates
    df = df.drop_duplicates()

    # Remove cancelled transactions (InvoiceNo starts with 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # Remove negative / zero quantities and prices
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Feature engineering
    df = df.copy()  # ensure no SettingWithCopyWarning under CoW
    df["Revenue"]   = df["Quantity"] * df["UnitPrice"]
    df["Year"]      = df["InvoiceDate"].dt.year
    df["Month"]     = df["InvoiceDate"].dt.month
    df["Day"]       = df["InvoiceDate"].dt.day
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    return df.reset_index(drop=True)


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a simple summary of the dataset."""
    return {
        "total_rows":        len(df),
        "total_columns":     len(df.columns),
        "date_range":        f"{df['InvoiceDate'].min().date()} → {df['InvoiceDate'].max().date()}",
        "unique_customers":  df["CustomerID"].nunique(),
        "unique_products":   df["StockCode"].nunique(),
        "unique_countries":  df["Country"].nunique(),
        "missing_values":    int(df.isnull().sum().sum()),
    }


# ── Sample data generator ─────────────────────────────────────────────────────

def generate_sample_data(n_rows: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic Online Retail dataset so the app works
    out-of-the-box without uploading a file.
    """
    rng = np.random.default_rng(seed)

    products = [
        ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER",   2.55),
        ("71053",  "WHITE METAL LANTERN",                   3.39),
        ("84406B", "CREAM CUPID HEARTS COAT HANGER",        2.75),
        ("84029G", "KNITTED UNION FLAG HOT WATER BOTTLE",   3.39),
        ("84029E", "RED WOOLLY HOTTIE WHITE HEART",          3.39),
        ("22752",  "SET 7 BABUSHKA NESTING BOXES",           7.65),
        ("21730",  "GLASS STAR FROSTED T-LIGHT HOLDER",      4.25),
        ("22633",  "HAND WARMER UNION JACK",                 1.85),
        ("22632",  "HAND WARMER RED POLKA DOT",              1.85),
        ("21212",  "PACK OF 72 RETROSPOT CAKE CASES",        0.55),
        ("20685",  "DOORMAT FAIRY CAKE",                     7.08),
        ("23203",  "JUMBO BAG VINTAGE DOILY",                1.65),
        ("23209",  "JUMBO SHOPPER VINTAGE RED PAISLEY",      1.65),
        ("22423",  "REGENCY CAKESTAND 3 TIER",              12.75),
        ("47566",  "PARTY BUNTING",                          4.95),
    ]

    countries = [
        ("United Kingdom",   0.60), ("Germany",   0.07), ("France",   0.07),
        ("EIRE",             0.04), ("Spain",     0.03), ("Netherlands", 0.03),
        ("Belgium",          0.02), ("Switzerland", 0.02), ("Portugal", 0.02),
        ("Australia",        0.01), ("Norway",    0.01), ("Italy",    0.01),
        ("Channel Islands",  0.01), ("Finland",   0.01), ("Cyprus",   0.01),
    ]

    country_names = [c[0] for c in countries]
    country_probs = [c[1] for c in countries]
    country_probs[-1] += max(0.0, 1 - sum(country_probs))  # normalise

    n_customers   = 600
    customer_ids  = rng.integers(12000, 18000, size=n_customers)

    start = pd.Timestamp("2010-12-01")
    end   = pd.Timestamp("2011-12-09")
    date_range_days = (end - start).days

    date_offsets = rng.integers(0, date_range_days, size=n_rows)
    cust_idx     = rng.integers(0, n_customers,      size=n_rows)
    prod_idx     = rng.integers(0, len(products),    size=n_rows)
    quantities   = rng.integers(1, 20,               size=n_rows)
    ctry_idx     = rng.choice(len(country_names),    size=n_rows, p=country_probs)
    inv_ids      = (np.arange(n_rows) // 5) + 536365

    rows = []
    for i in range(n_rows):
        sc, desc, price = products[prod_idx[i]]
        rows.append({
            "InvoiceNo":   str(inv_ids[i]),
            "StockCode":   sc,
            "Description": desc,
            "Quantity":    int(quantities[i]),
            "InvoiceDate": start + pd.Timedelta(days=int(date_offsets[i])),
            "UnitPrice":   round(float(price) * float(rng.uniform(0.9, 1.1)), 2),
            "CustomerID":  float(customer_ids[cust_idx[i]]),
            "Country":     country_names[ctry_idx[i]],
        })

    return pd.DataFrame(rows)
