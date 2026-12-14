"""Traceable business KPIs and descriptive analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_revenue(quantity: pd.Series | float, unit_price: pd.Series | float,
                      discount: pd.Series | float = 0) -> pd.Series | float:
    return quantity * unit_price - discount


def calculate_cost(quantity: pd.Series | float, unit_cost: pd.Series | float) -> pd.Series | float:
    return quantity * unit_cost


def calculate_gross_profit(revenue: pd.Series | float, cost: pd.Series | float) -> pd.Series | float:
    return revenue - cost


def with_financial_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill only missing derived columns; existing source figures remain intact."""
    df = frame.copy()
    if "revenue" not in df and {"quantity", "unit_price"}.issubset(df.columns):
        discount = df["discount"] if "discount" in df else 0
        df["revenue"] = calculate_revenue(df["quantity"], df["unit_price"], discount)
    elif {"revenue", "quantity", "unit_price"}.issubset(df.columns):
        discount = df["discount"] if "discount" in df else 0
        calculated = calculate_revenue(df["quantity"], df["unit_price"], discount)
        df["revenue"] = df["revenue"].where(df["revenue"].notna(), calculated)
    if "cost" not in df and {"quantity", "unit_cost"}.issubset(df.columns):
        df["cost"] = calculate_cost(df["quantity"], df["unit_cost"])
    elif {"cost", "quantity", "unit_cost"}.issubset(df.columns):
        calculated = calculate_cost(df["quantity"], df["unit_cost"])
        df["cost"] = df["cost"].where(df["cost"].notna(), calculated)
    if "profit" not in df and {"revenue", "cost"}.issubset(df.columns):
        df["profit"] = calculate_gross_profit(df["revenue"], df["cost"])
    elif {"profit", "revenue", "cost"}.issubset(df.columns):
        calculated = calculate_gross_profit(df["revenue"], df["cost"])
        df["profit"] = df["profit"].where(df["profit"].notna(), calculated)
    return df


def valid_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    df = with_financial_fields(frame)
    if "_invalid_reason" in df:
        df = df[df["_invalid_reason"].fillna("").eq("")]
    if "_duplicate_record" in df:
        df = df[~df["_duplicate_record"].fillna(False).astype(bool)]
    if "transaction_date" in df:
        df = df[df["transaction_date"].notna()]
    if "revenue" in df:
        df = df[df["revenue"].notna()]
    elif {"quantity", "unit_price"}.issubset(df.columns):
        df = df[df["quantity"].notna() & df["unit_price"].notna()]
    return df.copy()


def filter_transactions(frame: pd.DataFrame, start: Any = None, end: Any = None,
                        branches: list[str] | None = None, categories: list[str] | None = None,
                        products: list[str] | None = None) -> pd.DataFrame:
    df = frame.copy()
    if "transaction_date" in df:
        dates = pd.to_datetime(df["transaction_date"], errors="coerce")
        if start is not None:
            df = df.loc[dates >= pd.Timestamp(start)]
            dates = pd.to_datetime(df["transaction_date"], errors="coerce")
        if end is not None:
            df = df.loc[dates < pd.Timestamp(end) + pd.Timedelta(days=1)]
    for col, selection in (("branch", branches), ("category", categories), ("product_name", products)):
        if selection and col in df:
            df = df[df[col].astype(str).isin(selection)]
    return df.copy()


def _sum_or_none(frame: pd.DataFrame, field: str) -> float | None:
    if field not in frame or not frame[field].notna().any():
        return None
    return float(frame[field].sum())


def compare_growth(frame: pd.DataFrame, value_col: str, date_col: str = "transaction_date") -> dict[str, float | None]:
    """Compare current available span with the immediately preceding equal span."""
    if date_col not in frame or value_col not in frame or frame.empty:
        return {"current": None, "previous": None, "growth_pct": None}
    df = frame[[date_col, value_col]].dropna().copy()
    if df.empty:
        return {"current": None, "previous": None, "growth_pct": None}
    df[date_col] = pd.to_datetime(df[date_col])
    end = df[date_col].max().normalize()
    start = df[date_col].min().normalize()
    days = max(1, (end - start).days + 1)
    # Compare the later half of the observed range with the immediately preceding
    # equal-length half; do not report growth if the source lacks both periods.
    current_days = max(1, days // 2)
    current_start = end - pd.Timedelta(days=current_days - 1)
    prev_end = current_start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=current_days - 1)
    current = df.loc[df[date_col].between(current_start, end), value_col].sum()
    previous = df.loc[df[date_col].between(prev_start, prev_end), value_col].sum()
    growth = (float(current - previous) / abs(float(previous)) * 100) if previous else None
    return {"current": float(current), "previous": float(previous), "growth_pct": growth}


def monthly_growth(frame: pd.DataFrame, value_col: str = "revenue") -> pd.DataFrame:
    if "transaction_date" not in frame or value_col not in frame:
        return pd.DataFrame(columns=["month", value_col, "previous", "growth_pct"])
    df = frame.dropna(subset=["transaction_date", value_col]).copy()
    df["month"] = pd.to_datetime(df["transaction_date"]).dt.to_period("M").dt.to_timestamp()
    result = df.groupby("month", as_index=False)[value_col].sum().sort_values("month")
    result["previous"] = result[value_col].shift(1)
    result["growth_pct"] = np.where(result["previous"].ne(0), (result[value_col] / result["previous"] - 1) * 100, np.nan)
    return result


def transaction_kpis(frame: pd.DataFrame, expenses: pd.DataFrame | None = None) -> dict[str, Any]:
    df = valid_transactions(frame)
    revenue = _sum_or_none(df, "revenue")
    cost = _sum_or_none(df, "cost")
    gross_profit = _sum_or_none(df, "profit")
    if gross_profit is None and revenue is not None and cost is not None:
        gross_profit = revenue - cost
    expense_total = None
    operating_profit = None
    if expenses is not None and not expenses.empty and "amount" in expenses:
        expense_total = float(expenses["amount"].dropna().sum())
        if gross_profit is not None:
            operating_profit = gross_profit - expense_total
    transaction_count = int(df["transaction_id"].nunique()) if "transaction_id" in df else int(len(df))
    customer_count = int(df["customer_id"].nunique()) if "customer_id" in df else None
    units = float(df["quantity"].sum()) if "quantity" in df and df["quantity"].notna().any() else None
    revenue_growth = compare_growth(df, "revenue").get("growth_pct")
    profit_growth = compare_growth(df, "profit").get("growth_pct") if "profit" in df else None
    return {
        "revenue": revenue,
        "cost": cost,
        "gross_profit": gross_profit,
        "expenses": expense_total,
        "operating_profit": operating_profit,
        "net_profit": None,
        "gross_margin_pct": gross_profit / revenue * 100 if gross_profit is not None and revenue else None,
        "operating_margin_pct": operating_profit / revenue * 100 if operating_profit is not None and revenue else None,
        "net_margin_pct": None,
        "transactions": transaction_count,
        "units": units,
        "average_order_value": revenue / transaction_count if revenue is not None and transaction_count else None,
        "active_customers": customer_count,
        "revenue_growth_pct": revenue_growth,
        "profit_growth_pct": profit_growth,
    }


def aggregate_sales(frame: pd.DataFrame, grain: str = "Month", value: str = "revenue") -> pd.DataFrame:
    if frame.empty or "transaction_date" not in frame or value not in frame:
        return pd.DataFrame(columns=["period", value])
    df = valid_transactions(frame).dropna(subset=[value]).copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    frequency = {"Day": "D", "Week": "W-MON", "Month": "MS", "Quarter": "QS"}.get(grain, "MS")
    series = df.set_index("transaction_date")[value].resample(frequency).sum().rename(value)
    return series.rename_axis("period").reset_index()


def product_performance(frame: pd.DataFrame) -> pd.DataFrame:
    df = valid_transactions(frame)
    if df.empty or "product_id" not in df:
        return pd.DataFrame()
    group = [c for c in ("product_id", "product_name", "category") if c in df.columns]
    aggregations: dict[str, tuple[str, str]] = {}
    if "revenue" in df: aggregations["revenue"] = ("revenue", "sum")
    if "profit" in df: aggregations["gross_profit"] = ("profit", "sum")
    if "quantity" in df: aggregations["units"] = ("quantity", "sum")
    if not aggregations: return pd.DataFrame()
    out = df.groupby(group, dropna=False).agg(**aggregations).reset_index()
    if "revenue" in out and "gross_profit" in out:
        out["margin_pct"] = np.where(out["revenue"].ne(0), out["gross_profit"] / out["revenue"] * 100, np.nan)
        out["revenue_contribution_pct"] = out["revenue"] / out["revenue"].sum() * 100 if out["revenue"].sum() else np.nan
    if "transaction_date" in df and "revenue" in df:
        dates = pd.to_datetime(df.transaction_date, errors="coerce")
        midpoint = dates.min() + (dates.max() - dates.min()) / 2
        earlier = df.loc[dates <= midpoint].groupby("product_id").revenue.sum()
        later = df.loc[dates > midpoint].groupby("product_id").revenue.sum()
        out["growth_pct"] = out.product_id.map(lambda product: (later.get(product, 0) / earlier.get(product) - 1) * 100 if earlier.get(product, 0) else np.nan)
    return out.sort_values("revenue", ascending=False) if "revenue" in out else out


def abc_classification(products: pd.DataFrame, a_cutoff: float = 0.80, b_cutoff: float = 0.95) -> pd.DataFrame:
    if not 0 < a_cutoff < b_cutoff <= 1:
        raise ValueError("ABC cutoffs must satisfy 0 < A < B <= 1.")
    if products.empty or "revenue" not in products:
        return products.copy()
    out = products.sort_values("revenue", ascending=False).copy()
    total = out["revenue"].sum()
    out["revenue_share"] = out["revenue"] / total if total else 0.0
    out["cumulative_revenue_share"] = out["revenue_share"].cumsum()
    # The product that crosses a threshold belongs to that class so A/B represent
    # approximately the stated contribution rather than stopping just before it.
    before_this_product = out["cumulative_revenue_share"] - out["revenue_share"]
    out["abc_class"] = np.select([before_this_product < a_cutoff,
                                  before_this_product < b_cutoff], ["A", "B"], default="C")
    return out


def rfm_analysis(frame: pd.DataFrame, as_of: Any = None) -> pd.DataFrame:
    df = valid_transactions(frame)
    required = {"customer_id", "transaction_date", "revenue"}
    if not required.issubset(df.columns) or df.empty:
        return pd.DataFrame()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    as_of_date = pd.Timestamp(as_of) if as_of is not None else df["transaction_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency_days=("transaction_date", lambda dates: int((as_of_date - dates.max()).days)),
        frequency=("transaction_id", "nunique") if "transaction_id" in df else ("transaction_date", "count"),
        monetary=("revenue", "sum"),
    ).reset_index()
    def score(series: pd.Series, ascending: bool = True) -> pd.Series:
        ranks = series.rank(method="first", ascending=ascending)
        if ranks.nunique() <= 1:
            return pd.Series(3, index=series.index)
        # Scale ordinal cohort ranks to the conventional 1–5 range even when a
        # small customer sample cannot form five non-empty quantile bins.
        scaled = 1 + ((ranks - ranks.min()) / (ranks.max() - ranks.min()) * 4).round().astype(int)
        return scaled.clip(1, 5)
    rfm["R"] = score(rfm["recency_days"], ascending=False)
    rfm["F"] = score(rfm["frequency"], ascending=True)
    rfm["M"] = score(rfm["monetary"], ascending=True)
    rfm["rfm_score"] = rfm[["R", "F", "M"]].sum(axis=1)
    rfm["segment"] = np.select(
        [((rfm.R >= 4) & (rfm.F >= 4) & (rfm.M >= 4)),
         ((rfm.R >= 3) & (rfm.F >= 4)),
         ((rfm.R >= 4) & (rfm.F >= 2)),
         (rfm.R >= 4), (rfm.R <= 2) & (rfm.F >= 3), (rfm.R <= 2)],
        ["Champions", "Loyal customers", "Potential loyalists", "Recent customers", "At-risk customers", "Lost customers"],
        default="Customers to nurture")
    return rfm.sort_values(["rfm_score", "monetary"], ascending=False)


def customer_clusters(frame: pd.DataFrame, n_clusters: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    rfm = rfm_analysis(frame)
    if len(rfm) < 2:
        return rfm, pd.DataFrame()
    k = max(2, min(int(n_clusters), len(rfm)))
    features = ["recency_days", "frequency", "monetary"]
    scaled = StandardScaler().fit_transform(np.log1p(rfm[features].clip(lower=0)))
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm["cluster"] = model.fit_predict(scaled)
    profile = rfm.groupby("cluster").agg(
        customers=("customer_id", "count"), revenue=("monetary", "sum"),
        average_recency=("recency_days", "mean"), average_frequency=("frequency", "mean"),
        average_spend=("monetary", "mean"),
    ).reset_index()
    profile["revenue_share_pct"] = profile["revenue"] / profile["revenue"].sum() * 100 if profile["revenue"].sum() else 0
    profile["characteristic"] = profile.apply(
        lambda r: "Higher value / recent activity" if r.average_spend >= profile.average_spend.median() and r.average_recency <= profile.average_recency.median()
        else ("High spend / less recent" if r.average_spend >= profile.average_spend.median() else "Lower spend / nurture opportunity"), axis=1)
    return rfm, profile


def branch_performance(frame: pd.DataFrame) -> pd.DataFrame:
    df = valid_transactions(frame)
    if df.empty or "branch" not in df:
        return pd.DataFrame()
    agg: dict[str, tuple[str, str]] = {}
    if "revenue" in df: agg["revenue"] = ("revenue", "sum")
    if "profit" in df: agg["gross_profit"] = ("profit", "sum")
    if "quantity" in df: agg["units"] = ("quantity", "sum")
    if "transaction_id" in df: agg["transactions"] = ("transaction_id", "nunique")
    else: agg["transactions"] = ("branch", "size")
    if "customer_id" in df: agg["customers"] = ("customer_id", "nunique")
    out = df.groupby("branch", dropna=False).agg(**agg).reset_index()
    out["average_order_value"] = out["revenue"] / out["transactions"] if "revenue" in out else np.nan
    if "gross_profit" in out and "revenue" in out:
        out["margin_pct"] = np.where(out.revenue.ne(0), out.gross_profit / out.revenue * 100, np.nan)
    if "transaction_date" in df and "revenue" in df:
        dates = pd.to_datetime(df.transaction_date)
        half = dates.min() + (dates.max() - dates.min()) / 2
        old = df[dates <= half].groupby("branch").revenue.sum()
        recent = df[dates > half].groupby("branch").revenue.sum()
        span = max(1, len(recent.index.union(old.index)))
        out["growth_pct"] = out.branch.map(lambda b: (recent.get(b, 0) - old.get(b, 0)) / old.get(b, 0) * 100 if old.get(b, 0) else np.nan)
    return out.sort_values("revenue", ascending=False)
