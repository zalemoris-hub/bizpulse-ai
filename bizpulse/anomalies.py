"""Isolation Forest anomaly flags for transactions and business aggregates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _score(frame: pd.DataFrame, feature_columns: list[str], contamination: float,
           min_records: int = 10) -> pd.DataFrame:
    usable = frame.copy()
    matrix = usable[feature_columns].replace([np.inf, -np.inf], np.nan)
    valid = matrix.notna().all(axis=1)
    result = usable.loc[valid].copy()
    matrix = matrix.loc[valid]
    if len(result) < min_records:
        return pd.DataFrame()
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
    model.fit(matrix)
    result["anomaly_score"] = -model.decision_function(matrix)
    result["is_anomaly"] = model.predict(matrix) == -1
    return result.sort_values("anomaly_score", ascending=False)


def detect_anomalies(transactions: pd.DataFrame, expenses: pd.DataFrame | None = None,
                     mode: str = "Transactions", contamination: float = 0.02) -> pd.DataFrame:
    if not 0.005 <= contamination <= 0.15:
        raise ValueError("Contamination must be between 0.5% and 15%.")
    if mode == "Transactions":
        if transactions.empty:
            return pd.DataFrame()
        df = transactions.copy()
        features = [c for c in ("revenue", "discount", "quantity", "unit_price", "profit") if c in df]
        if len(features) < 2:
            return pd.DataFrame()
        result = _score(df, features, contamination)
        if result.empty:
            return result
        result["metric"] = result.get("transaction_id", pd.Series(result.index.astype(str), index=result.index))
        result["observed"] = result["revenue"] if "revenue" in result else result[features[0]]
        result["expected"] = result.groupby("branch")["observed"].transform("median") if "branch" in result else result["observed"].median()
        result["explanation"] = result.apply(lambda r: f"Flagged by Isolation Forest; observed {r['observed']:,.2f} versus peer median {r['expected']:,.2f}.", axis=1)
        return result
    if mode == "Daily revenue":
        if transactions.empty or "transaction_date" not in transactions or "revenue" not in transactions:
            return pd.DataFrame()
        daily = transactions.assign(transaction_date=pd.to_datetime(transactions.transaction_date, errors="coerce")).dropna(subset=["transaction_date"])
        daily = daily.groupby(daily.transaction_date.dt.floor("D")).revenue.sum().rename("observed").rename_axis("date").reset_index()
        daily["expected"] = daily.observed.rolling(14, min_periods=3, center=True).median().fillna(daily.observed.median())
        daily["dayofweek"] = pd.to_datetime(daily.date).dt.dayofweek
        result = _score(daily, ["observed", "dayofweek", "expected"], contamination)
        if result.empty: return result
        result["metric"] = "Daily revenue"
        result["explanation"] = result.apply(lambda r: f"Daily revenue was {r.observed:,.2f}; local rolling median was {r.expected:,.2f}. Isolation Forest flagged the pattern for review.", axis=1)
        return result
    if mode == "Operating expenses":
        if expenses is None or expenses.empty or "amount" not in expenses:
            return pd.DataFrame()
        df = expenses.copy()
        df["observed"] = pd.to_numeric(df["amount"], errors="coerce")
        result = _score(df, ["observed"], contamination)
        if result.empty: return result
        result["expected"] = result.groupby("expense_category")["observed"].transform("median") if "expense_category" in result else result.observed.median()
        result["metric"] = result.get("expense_category", "Operating expense")
        result["explanation"] = result.apply(lambda r: f"Expense amount {r.observed:,.2f} differs from the comparison distribution (median {r.expected:,.2f}). Review the source record.", axis=1)
        return result
    if mode == "Product sales":
        if transactions.empty or "product_id" not in transactions or "revenue" not in transactions:
            return pd.DataFrame()
        fields = {"observed": ("revenue", "sum")}
        if "quantity" in transactions: fields["units"] = ("quantity", "sum")
        if "profit" in transactions: fields["gross_profit"] = ("profit", "sum")
        keys = [c for c in ("product_id", "product_name", "category") if c in transactions]
        products = transactions.groupby(keys, dropna=False).agg(**fields).reset_index()
        features = [c for c in ("observed", "units", "gross_profit") if c in products]
        result = _score(products, features, contamination)
        if result.empty: return result
        result["expected"] = result.observed.median()
        result["metric"] = result.get("product_name", result.product_id)
        result["explanation"] = result.apply(lambda r: f"Product total {r.observed:,.2f} is unusual relative to the product portfolio (median {r.expected:,.2f}).", axis=1)
        return result
    if mode == "Branch performance":
        if transactions.empty or "branch" not in transactions or "revenue" not in transactions:
            return pd.DataFrame()
        aggregations = {"observed": ("revenue", "sum"), "transactions": ("transaction_id", "nunique")} if "transaction_id" in transactions else {"observed": ("revenue", "sum"), "transactions": ("branch", "size")}
        if "profit" in transactions: aggregations["gross_profit"] = ("profit", "sum")
        branches = transactions.groupby("branch").agg(**aggregations).reset_index()
        # Branch portfolios are intentionally small: six branches are enough to
        # fit the model and compare each branch against its peers.
        result = _score(branches, [c for c in ("observed", "transactions", "gross_profit") if c in branches],
                        contamination, min_records=5)
        if result.empty: return result
        result["expected"] = result.observed.median()
        result["metric"] = result.branch
        result["explanation"] = result.apply(lambda r: f"Branch revenue {r.observed:,.2f} is unusual versus the branch distribution (median {r.expected:,.2f}); investigate context.", axis=1)
        return result
    raise ValueError(f"Unknown anomaly mode: {mode}")
