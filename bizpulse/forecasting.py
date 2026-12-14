"""Time-ordered revenue forecasting with baseline comparison and holdout metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def _daily_revenue(frame: pd.DataFrame) -> pd.Series:
    if "transaction_date" not in frame or "revenue" not in frame:
        return pd.Series(dtype=float)
    df = frame.dropna(subset=["transaction_date", "revenue"]).copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    df = df.dropna(subset=["transaction_date"])
    if "_invalid_reason" in df:
        df = df[df["_invalid_reason"].fillna("").eq("")]
    if df.empty:
        return pd.Series(dtype=float)
    return df.set_index("transaction_date")["revenue"].resample("D").sum().asfreq("D", fill_value=0.0).astype(float)


def _seasonal_naive(train: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    if train.empty:
        return np.zeros(len(dates))
    recent = train.tail(56)
    weekday_means = recent.groupby(recent.index.day_of_week).mean()
    fallback = float(train.tail(28).mean())
    return np.array([float(weekday_means.get(d.day_of_week, fallback)) for d in dates], dtype=float)


def _make_features(series: pd.Series) -> pd.DataFrame:
    idx = series.index
    out = pd.DataFrame(index=idx)
    out["dayofweek"] = idx.day_of_week
    out["dayofyear"] = idx.day_of_year
    out["month"] = idx.month
    out["weekofyear"] = idx.isocalendar().week.astype(int).to_numpy()
    for lag in (1, 7, 14, 28):
        out[f"lag_{lag}"] = series.shift(lag)
    out["rolling_7"] = series.shift(1).rolling(7).mean()
    out["rolling_28"] = series.shift(1).rolling(28).mean()
    return out


def _rf_recursive(train: pd.Series, dates: pd.DatetimeIndex, model: RandomForestRegressor | None = None) -> np.ndarray:
    history = train.copy()
    predictions = []
    features = _make_features(history)
    usable = features.dropna().index
    if model is None:
        if len(usable) < 30:
            return _seasonal_naive(train, dates)
        model = RandomForestRegressor(n_estimators=140, min_samples_leaf=3, max_features=0.9, random_state=42, n_jobs=-1)
        model.fit(features.loc[usable], history.loc[usable])
    for date in dates:
        extended = pd.concat([history, pd.Series([np.nan], index=[date])])
        x = _make_features(extended).loc[[date]]
        if x.isna().any(axis=None):
            value = float(_seasonal_naive(history, pd.DatetimeIndex([date]))[0])
        else:
            value = max(0.0, float(model.predict(x)[0]))
        predictions.append(value)
        history.loc[date] = value
    return np.asarray(predictions)


def _ets_forecast(train: pd.Series, horizon: int) -> np.ndarray | None:
    if len(train) < 28:
        return None
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                                     initialization_method="estimated").fit(optimized=True)
        return np.maximum(0.0, np.asarray(model.forecast(horizon), dtype=float))
    except Exception:
        return None


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape_pct": mape,
    }


def forecast_revenue(frame: pd.DataFrame, horizon: int = 30, selected_model: str = "Auto") -> dict[str, Any]:
    """Backtest candidates on the final chronological 30 days, then forecast forward."""
    if horizon not in {30, 60, 90}:
        raise ValueError("Forecast horizon must be 30, 60 or 90 days.")
    series = _daily_revenue(frame)
    if len(series) < 60:
        return {"available": False, "reason": "At least 60 daily observations are required for a holdout comparison.",
                "history": series, "forecast": pd.DataFrame(), "metrics": pd.DataFrame()}

    validation_size = min(30, max(14, int(len(series) * 0.2)))
    train, test = series.iloc[:-validation_size], series.iloc[-validation_size:]
    baseline_predictions = _seasonal_naive(train, test.index)
    candidates: dict[str, np.ndarray] = {"Seasonal naive baseline": baseline_predictions}
    ets_predictions = _ets_forecast(train, len(test))
    if ets_predictions is not None:
        candidates["Exponential smoothing"] = ets_predictions
    rf_predictions = _rf_recursive(train, test.index)
    if len(train) >= 60:
        candidates["Random forest regression"] = rf_predictions
    metrics_by_name = {name: _metrics(test.to_numpy(), pred) for name, pred in candidates.items()}
    metrics = pd.DataFrame([{"model": name, **values} for name, values in metrics_by_name.items()]).sort_values("mae")
    baseline_mae = metrics_by_name["Seasonal naive baseline"]["mae"]
    if selected_model == "Auto" or selected_model not in candidates:
        chosen = min((n for n in candidates if n != "Seasonal naive baseline"),
                     key=lambda n: metrics_by_name[n]["mae"], default="Seasonal naive baseline")
        if metrics_by_name[chosen]["mae"] > baseline_mae:
            chosen = "Seasonal naive baseline"
    else:
        chosen = selected_model

    future_dates = pd.date_range(series.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    if chosen == "Seasonal naive baseline":
        future_predictions = _seasonal_naive(series, future_dates)
    elif chosen == "Exponential smoothing":
        future_predictions = _ets_forecast(series, horizon)
        if future_predictions is None:
            chosen = "Seasonal naive baseline"
            future_predictions = _seasonal_naive(series, future_dates)
    else:
        future_predictions = _rf_recursive(series, future_dates)
    chosen_rmse = float(metrics_by_name[chosen]["rmse"])
    interval_width = 1.96 * chosen_rmse
    forecast = pd.DataFrame({
        "date": future_dates,
        "predicted_revenue": np.maximum(0.0, future_predictions),
        "lower_95_approx": np.maximum(0.0, future_predictions - interval_width),
        "upper_95_approx": np.maximum(0.0, future_predictions + interval_width),
    })
    backtest = pd.DataFrame({"date": test.index, "actual": test.values,
                             "baseline": baseline_predictions, "selected_prediction": candidates[chosen]})
    return {
        "available": True,
        "history": series,
        "forecast": forecast,
        "metrics": metrics,
        "backtest": backtest,
        "selected_model": chosen,
        "selected_metrics": metrics_by_name[chosen],
        "validation_days": validation_size,
        "baseline_mae": float(baseline_mae),
        "beats_baseline": bool(metrics_by_name[chosen]["mae"] < baseline_mae),
        "methodology": "Chronological holdout at the end of the daily series. The model is selected against a weekday seasonal-naive baseline using MAE. Bands are approximate 1.96 × holdout RMSE, not formal prediction intervals.",
    }
