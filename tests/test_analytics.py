import numpy as np
import pandas as pd

from bizpulse.analytics import (
    abc_classification,
    calculate_cost,
    calculate_gross_profit,
    calculate_revenue,
    monthly_growth,
    rfm_analysis,
    customer_clusters,
    transaction_kpis,
)
from bizpulse.anomalies import detect_anomalies
from bizpulse.forecasting import forecast_revenue


def test_revenue_cost_profit_and_margin_reconcile_independently():
    quantity = pd.Series([2, 3, 1])
    price = pd.Series([10.0, 7.0, 15.0])
    discount = pd.Series([1.0, 0.0, 2.0])
    unit_cost = pd.Series([6.0, 4.0, 9.0])
    expected_revenue = pd.Series([19.0, 21.0, 13.0])
    expected_cost = pd.Series([12.0, 12.0, 9.0])
    revenue = calculate_revenue(quantity, price, discount)
    cost = calculate_cost(quantity, unit_cost)
    profit = calculate_gross_profit(revenue, cost)
    assert np.allclose(revenue, expected_revenue)
    assert np.allclose(cost, expected_cost)
    assert np.allclose(profit, [7, 9, 4])
    assert round(float(profit.sum() / revenue.sum() * 100), 2) == 37.74


def test_monthly_growth_is_calculated_from_adjacent_months():
    frame = pd.DataFrame({"transaction_date": pd.date_range("2025-01-01", periods=3, freq="MS"),
                          "revenue": [100, 120, 90]})
    result = monthly_growth(frame)
    assert pd.isna(result.iloc[0].growth_pct)
    assert round(result.iloc[1].growth_pct, 2) == 20.00
    assert round(result.iloc[2].growth_pct, 2) == -25.00


def test_rfm_calculations_use_observed_customer_history():
    frame = pd.DataFrame({
        "transaction_id": ["t1", "t2", "t3", "t4", "t5", "t6"],
        "customer_id": ["c1", "c1", "c2", "c2", "c3", "c3"],
        "transaction_date": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-02-10", "2025-03-01", "2025-02-28", "2025-03-02"]),
        "revenue": [10, 20, 7, 9, 100, 100],
    })
    rfm = rfm_analysis(frame)
    c3 = rfm.set_index("customer_id").loc["c3"]
    assert c3.recency_days == 1
    assert c3.frequency == 2
    assert c3.monetary == 200
    assert c3.R >= 4


def test_kmeans_customer_clustering_returns_measured_profiles():
    rows = []
    for customer, base, gap in [("c1", 15, 20), ("c2", 80, 5), ("c3", 250, 2), ("c4", 35, 12)]:
        for index in range(4 if customer in {"c2", "c3"} else 2):
            rows.append({"transaction_id": f"{customer}_{index}", "customer_id": customer,
                         "transaction_date": pd.Timestamp("2025-06-30") - pd.Timedelta(days=gap + index * 30),
                         "revenue": base * (index + 1)})
    clustered, profile = customer_clusters(pd.DataFrame(rows), 2)
    assert clustered.cluster.nunique() == 2
    assert profile.customers.sum() == 4
    assert profile.revenue_share_pct.sum() > 99.9


def test_abc_classification_uses_cumulative_revenue_thresholds():
    products = pd.DataFrame({"product_id": ["a", "b", "c", "d"], "revenue": [60, 25, 10, 5]})
    result = abc_classification(products, 0.80, 0.95).set_index("product_id")
    assert result.loc["a", "abc_class"] == "A"
    assert result.loc["b", "abc_class"] == "A"
    assert result.loc["c", "abc_class"] == "B"
    assert result.loc["d", "abc_class"] == "C"


def test_forecast_evaluation_uses_chronological_holdout_and_baseline():
    dates = pd.date_range("2025-01-01", periods=180, freq="D")
    day = np.arange(len(dates))
    revenue = 120 + 0.35 * day + 18 * np.sin(2 * np.pi * day / 7)
    frame = pd.DataFrame({"transaction_date": dates, "revenue": revenue})
    result = forecast_revenue(frame, 30, "Auto")
    assert result["available"] is True
    assert result["validation_days"] >= 14
    assert "Seasonal naive baseline" in set(result["metrics"].model)
    assert result["forecast"].shape[0] == 30
    assert result["backtest"].date.min() > frame.transaction_date.iloc[-result["validation_days"] - 1]
    assert set(["mae", "rmse", "mape_pct"]).issubset(result["metrics"].columns)


def test_isolation_forest_flags_outlier_without_calling_it_fraud():
    values = [10.0 + i % 4 for i in range(50)] + [500.0]
    frame = pd.DataFrame({
        "transaction_id": [f"t{i}" for i in range(len(values))],
        "transaction_date": pd.date_range("2025-01-01", periods=len(values), freq="D"),
        "quantity": [1] * len(values), "unit_price": values, "discount": [0.0] * len(values),
        "revenue": values, "profit": values,
    })
    result = detect_anomalies(frame, mode="Transactions", contamination=0.02)
    flags = result[result.is_anomaly]
    assert not flags.empty
    assert "anomaly_score" in flags.columns


def test_net_profit_is_not_returned_without_expense_records():
    frame = pd.DataFrame({"transaction_id": ["1"], "transaction_date": pd.to_datetime(["2025-01-01"]),
                         "revenue": [100], "cost": [60], "profit": [40], "quantity": [1]})
    result = transaction_kpis(frame)
    assert result["gross_profit"] == 40
    assert result["net_profit"] is None
