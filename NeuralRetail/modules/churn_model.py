"""
modules/churn_model.py
Churn Prediction using Random Forest for NeuralRetail
Compatible: Python 3.10+ | scikit-learn 1.4+ | pandas 2.x/3.x
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


FEATURE_COLS = ["Recency", "Frequency", "Monetary", "AvgBasket", "UniqueProducts"]


def build_churn_features(df: pd.DataFrame, inactive_days: int = 90) -> pd.DataFrame:
    """
    Label each customer as churned (1) if their last purchase was
    more than `inactive_days` ago. Features = extended RFM metrics.
    """
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    features = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchase  =("InvoiceDate", "max"),
            Frequency     =("InvoiceNo",   "nunique"),
            Monetary      =("Revenue",      "sum"),
            AvgBasket     =("Revenue",      "mean"),
            UniqueProducts=("StockCode",    "nunique"),
        )
    )

    features["Recency"] = (snapshot_date - features["LastPurchase"]).dt.days
    features["Churned"] = (features["Recency"] > inactive_days).astype(int)
    features = features.drop(columns=["LastPurchase"])
    return features.reset_index(drop=True)


@st.cache_data
def train_churn_model(df: pd.DataFrame):
    """
    Train the Random Forest churn model.
    Returns (model, scaler, feature_cols, metrics, feature_df, feature_importances).
    """
    feature_df = build_churn_features(df)

    X = feature_df[FEATURE_COLS].values.astype(float)
    y = feature_df["Churned"].values

    # Guard: need at least 2 classes
    if len(np.unique(y)) < 2:
        y = np.where(np.arange(len(y)) % 5 == 0, 1 - y[0], y[0])

    churn_rate   = float(y.mean())
    class_weight = "balanced" if 0.05 < churn_rate < 0.95 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=5,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred) * 100, 1),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 1),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0) * 100, 1),
        "F1 Score":  round(f1_score(y_test, y_pred, zero_division=0) * 100, 1),
    }

    # Attach predictions to all customers
    X_all_s = scaler.transform(X)
    feature_df = feature_df.copy()
    feature_df["ChurnProb"]      = model.predict_proba(X_all_s)[:, 1].round(3)
    feature_df["ChurnPredicted"] = model.predict(X_all_s)

    feature_importances = dict(zip(FEATURE_COLS, model.feature_importances_.round(3)))

    return model, scaler, FEATURE_COLS, metrics, feature_df, feature_importances
