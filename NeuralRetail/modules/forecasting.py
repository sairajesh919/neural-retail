"""
modules/forecasting.py
Sales Forecasting for NeuralRetail
Primary: Prophet 1.1.5+  |  Fallback: statsmodels ExponentialSmoothing
Compatible: Python 3.10+ | pandas 2.x/3.x | statsmodels 0.14+
"""

import pandas as pd
import numpy as np
import streamlit as st


def prepare_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue by day for time-series modelling."""
    daily = (
        df.groupby(df["InvoiceDate"].dt.normalize())["Revenue"]
        .sum()
        .reset_index()
    )
    daily.columns = ["ds", "y"]
    daily["ds"] = pd.to_datetime(daily["ds"])
    return daily.sort_values("ds").reset_index(drop=True)


@st.cache_data
def run_forecast(df: pd.DataFrame, periods: int = 30):
    """
    Train a forecasting model and return (forecast_df, metrics, model_name).
    Tries Prophet first, falls back to Exponential Smoothing.
    """
    daily = prepare_daily_sales(df)

    try:
        return _prophet_forecast(daily, periods)
    except Exception:
        return _exp_smoothing_forecast(daily, periods)


# ── Prophet ───────────────────────────────────────────────────────────────────

def _prophet_forecast(daily: pd.DataFrame, periods: int):
    from prophet import Prophet  # lazy import

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
    )
    model.fit(daily)

    future   = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    result.columns = ["Date", "Predicted", "Lower", "Upper"]

    # Clip negatives
    for col in ["Predicted", "Lower", "Upper"]:
        result[col] = result[col].clip(lower=0)

    train_pred = forecast.loc[forecast["ds"].isin(daily["ds"]), "yhat"].values
    actual     = daily["y"].values[: len(train_pred)]
    metrics    = _calc_metrics(actual, train_pred)

    result["Type"] = result["Date"].apply(
        lambda d: "Historical" if d <= daily["ds"].max() else "Forecast"
    )
    return result, metrics, "Prophet"


# ── Exponential Smoothing (fallback) ─────────────────────────────────────────

def _exp_smoothing_forecast(daily: pd.DataFrame, periods: int):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    ts = daily.set_index("ds")["y"].asfreq("D", fill_value=0)

    model = ExponentialSmoothing(
        ts,
        trend="add",
        seasonal="add",
        seasonal_periods=7,
    ).fit(optimized=True)

    fitted       = model.fittedvalues.clip(lower=0)
    future_vals  = model.forecast(periods).clip(lower=0)
    future_dates = pd.date_range(ts.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")

    hist_df = pd.DataFrame({
        "Date":      ts.index,
        "Predicted": fitted.values,
        "Lower":     (fitted.values * 0.88).clip(0),
        "Upper":     fitted.values * 1.12,
        "Type":      "Historical",
    })
    fore_df = pd.DataFrame({
        "Date":      future_dates,
        "Predicted": future_vals.values,
        "Lower":     (future_vals.values * 0.88).clip(0),
        "Upper":     future_vals.values * 1.12,
        "Type":      "Forecast",
    })
    result  = pd.concat([hist_df, fore_df], ignore_index=True)
    metrics = _calc_metrics(ts.values, fitted.values)
    return result, metrics, "Exponential Smoothing"


# ── Shared metrics ────────────────────────────────────────────────────────────

def _calc_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual    = np.array(actual,    dtype=float)
    predicted = np.array(predicted, dtype=float)
    mae       = float(np.mean(np.abs(actual - predicted)))
    rmse      = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mask      = actual != 0
    mape      = float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100) if mask.any() else 0.0
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}
