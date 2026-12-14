"""Evidence-first local business advisor with optional OpenAI enhancement."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from .analytics import abc_classification, branch_performance, compare_growth, product_performance, rfm_analysis, valid_transactions


def _money(value: Any) -> str:
    return "unavailable" if value is None or pd.isna(value) else f"{float(value):,.2f}"


def automated_insights(transactions: pd.DataFrame, expenses: pd.DataFrame | None = None) -> list[dict[str, str]]:
    """Create concise, ranked rules from measured changes in the active dataset."""
    df = valid_transactions(transactions)
    insights: list[dict[str, str]] = []
    if df.empty:
        return insights
    if "transaction_date" in df and "revenue" in df:
        monthly = df.assign(month=pd.to_datetime(df.transaction_date).dt.to_period("M").dt.to_timestamp()).groupby("month").revenue.sum().sort_index()
        if len(monthly) >= 2 and monthly.iloc[-2] != 0:
            change = (monthly.iloc[-1] / monthly.iloc[-2] - 1) * 100
            if abs(change) >= 8:
                direction = "rose" if change > 0 else "fell"
                insights.append({"priority": "High" if change < -15 else "Medium",
                                 "finding": f"Revenue {direction} {abs(change):.1f}% month over month.",
                                 "evidence": f"{monthly.index[-2]:%b %Y}: {_money(monthly.iloc[-2])}; {monthly.index[-1]:%b %Y}: {_money(monthly.iloc[-1])}.",
                                 "impact": "A sustained shift changes the sales run rate and may affect staffing and cash planning.",
                                 "action": "Review category, branch and transaction mix for the largest measured contribution to the change."})
    products = product_performance(df)
    if not products.empty and "margin_pct" in products:
        low = products.dropna(subset=["margin_pct"]).nsmallest(1, "margin_pct")
        if not low.empty:
            row = low.iloc[0]
            insights.append({"priority": "Medium", "finding": f"Lowest-margin product is {row.get('product_name', row.get('product_id'))}.",
                             "evidence": f"Gross margin {row.margin_pct:.1f}% on {_money(row.revenue)} revenue.",
                             "impact": "High sales volume at a low margin can constrain gross profit.",
                             "action": "Review supplier cost, realized discount and pricing for this product before changing its promotion."})
    branches = branch_performance(df)
    if len(branches) >= 2:
        low = branches.nsmallest(1, "revenue").iloc[0]
        high = branches.nlargest(1, "revenue").iloc[0]
        if high.revenue and low.revenue / high.revenue < 0.65:
            insights.append({"priority": "Medium", "finding": f"{low.branch} has materially lower revenue than {high.branch}.",
                             "evidence": f"{low.branch}: {_money(low.revenue)}; {high.branch}: {_money(high.revenue)} in the selected data.",
                             "impact": "The difference may reflect branch scale, trading days or product/customer mix; revenue alone does not establish underperformance.",
                             "action": "Compare like-for-like trading periods and local product/customer mix before reallocating resources."})
    if expenses is not None and not expenses.empty and "amount" in expenses:
        exp = expenses.copy()
        exp["amount"] = pd.to_numeric(exp.amount, errors="coerce")
        if len(exp) >= 6:
            median = exp.amount.median()
            unusual = exp[exp.amount > 2.0 * median]
            if not unusual.empty:
                row = unusual.nlargest(1, "amount").iloc[0]
                insights.append({"priority": "High", "finding": "An operating expense is more than twice the dataset median.",
                                 "evidence": f"{row.get('expense_category', 'Expense')}: {_money(row.amount)} on {row.get('expense_date', 'an uploaded date')} versus median {_money(median)}.",
                                 "impact": "The outlier may materially affect operating profit if it is a valid expense.",
                                 "action": "Check the source record, period allocation and supporting documentation."})
    return insights


def local_answer(question: str, transactions: pd.DataFrame, expenses: pd.DataFrame | None = None) -> dict[str, str]:
    """Answer common manager questions using calculations from the active data only."""
    df = valid_transactions(transactions)
    if df.empty:
        return {"finding": "There are no valid transactions in the active dataset.",
                "evidence": "No usable revenue or transaction rows were available for this analysis.",
                "significance": "The current dataset cannot support a business conclusion.",
                "recommendation": "Upload transaction data, map a date and a sales amount or the required quantity and price fields, then review data quality.",
                "limitations": "Invalid rows remain available for review but are excluded from analytical calculations."}
    q = question.lower()
    products = product_performance(df)
    branches = branch_performance(df)
    rfm = rfm_analysis(df)
    if any(w in q for w in ("product", "item", "sku")) and any(w in q for w in ("profit", "margin", "highest", "best")):
        col = "gross_profit" if "gross_profit" in products else "revenue"
        top = products.nlargest(1, col).iloc[0]
        label = top.get("product_name", top.get("product_id", "Top product"))
        margin_text = f" Margin is {top.margin_pct:.1f}%." if "margin_pct" in top and pd.notna(top.margin_pct) else ""
        return {"finding": f"{label} is the highest product by {('gross profit' if col == 'gross_profit' else 'revenue')} in the active data.",
                "evidence": f"Revenue {_money(top.get('revenue'))}; gross profit {_money(top.get('gross_profit'))}.{margin_text}",
                "significance": "This product currently contributes the most measured value on the selected criterion.",
                "recommendation": "Protect availability and compare its unit margin and discount rate before expanding promotions.",
                "limitations": "The result describes the selected date range and filters; it does not establish why customers bought the product."}
    if "branch" in q or "store" in q or "location" in q:
        if branches.empty:
            return {"finding": "Branch comparison is unavailable because no branch field is mapped.", "evidence": "No branch dimension is present.",
                    "significance": "Branch-level differences cannot be measured.", "recommendation": "Map the branch/store column in Data Management.",
                    "limitations": "No branch conclusions can be drawn from this dataset."}
        metric = "gross_profit" if any(w in q for w in ("profit", "margin")) and "gross_profit" in branches else "revenue"
        low = branches.nsmallest(1, metric).iloc[0]
        high = branches.nlargest(1, metric).iloc[0]
        return {"finding": f"{low.branch} ranks lowest and {high.branch} highest by {metric.replace('_', ' ')} in the active data.",
                "evidence": f"{low.branch}: {_money(low[metric])}; {high.branch}: {_money(high[metric])}.",
                "significance": "This identifies a comparison point; branches may differ in scale, operating days or mix.",
                "recommendation": "Compare average order value, transactions, margin and like-for-like periods before deciding on branch actions.",
                "limitations": "The comparison is descriptive and does not adjust for branch size or operating capacity."}
    if any(w in q for w in ("customer", "client", "loyal")):
        if rfm.empty:
            return {"finding": "Customer analysis is unavailable because customer IDs are missing or unmapped.", "evidence": "RFM requires customer ID, date and revenue.",
                    "significance": "Customer concentration and recency cannot be measured.", "recommendation": "Map customer IDs and transaction dates, then revisit Customer Intelligence.",
                    "limitations": "No customer identity or attributes are inferred."}
        top = rfm.nlargest(1, "monetary").iloc[0]
        share = top.monetary / rfm.monetary.sum() * 100 if rfm.monetary.sum() else 0
        return {"finding": f"{top.customer_id} is the highest-spending customer in the active dataset.",
                "evidence": f"Spend {_money(top.monetary)} across {int(top.frequency)} purchases; {share:.1f}% of customer-level revenue.",
                "significance": "A small group of customers may account for a meaningful share of sales.",
                "recommendation": "Review customer concentration and consider retention activity using permissioned contact data.",
                "limitations": "IDs are anonymous; the data contains no verified names or customer preferences."}
    if any(w in q for w in ("expense", "risk", "financial", "net profit", "profitability")):
        revenue = float(df.revenue.sum()) if "revenue" in df else None
        gross = float(df.profit.sum()) if "profit" in df else (float(df.revenue.sum() - df.cost.sum()) if {"revenue", "cost"}.issubset(df.columns) else None)
        evidence = [f"Revenue {_money(revenue)}", f"gross profit {_money(gross)}"]
        net = None
        if expenses is not None and not expenses.empty and gross is not None:
            exp_total = float(pd.to_numeric(expenses.amount, errors="coerce").sum())
            net = gross - exp_total
            evidence.append(f"operating expenses {_money(exp_total)}; operating profit after the provided expense file {_money(net)}")
        return {"finding": "The current data supports gross profit analysis" + (" and a simple operating profit estimate." if net is not None else "."),
                "evidence": "; ".join(evidence) + ".",
                "significance": "Gross profit excludes operating expenses. The calculated operating result only covers the expense records supplied.",
                "recommendation": "Review low-margin products, discounts and expense records; confirm that all operating expense categories and periods are included.",
                "limitations": "Operating profit is not net profit; taxes, interest and any unprovided expense categories are not assumed."}
    if any(w in q for w in ("declin", "growth", "revenue", "sales", "next month", "prioritize")):
        monthly = df.assign(month=pd.to_datetime(df.transaction_date).dt.to_period("M").dt.to_timestamp()).groupby("month").revenue.sum().sort_index()
        if len(monthly) >= 2 and monthly.iloc[-2] != 0:
            pct = (monthly.iloc[-1] / monthly.iloc[-2] - 1) * 100
            direction = "increased" if pct >= 0 else "declined"
            category_change = None
            if "category" in df:
                recent = df[pd.to_datetime(df.transaction_date).dt.to_period("M").dt.to_timestamp() == monthly.index[-1]].groupby("category").revenue.sum()
                prior = df[pd.to_datetime(df.transaction_date).dt.to_period("M").dt.to_timestamp() == monthly.index[-2]].groupby("category").revenue.sum()
                changes = recent.sub(prior, fill_value=0).sort_values()
                if len(changes): category_change = f"Largest category decline by amount: {changes.index[0]} ({_money(changes.iloc[0])})."
            return {"finding": f"Revenue {direction} {abs(pct):.1f}% between the last two observed calendar months.",
                    "evidence": f"{monthly.index[-2]:%b %Y}: {_money(monthly.iloc[-2])}; {monthly.index[-1]:%b %Y}: {_money(monthly.iloc[-1])}. " + (category_change or ""),
                    "significance": "This is a month-over-month movement in observed sales, not proof of its cause.",
                    "recommendation": "Check category, branch, transaction count, average order value and promotion mix for the largest contributors.",
                    "limitations": "The latest month may be incomplete; comparisons are not adjusted for trading days or seasonality."}
    total = float(df.revenue.sum()) if "revenue" in df else None
    return {"finding": "The active dataset contains measurable sales activity.",
            "evidence": f"{len(df):,} valid rows; revenue {_money(total)} across {df.transaction_date.min():%Y-%m-%d} to {df.transaction_date.max():%Y-%m-%d}.",
            "significance": "The analysis reflects observed values in the selected data and filters.",
            "recommendation": "Ask about revenue changes, product profit, branch comparisons, customer value or financial risks for a focused analysis.",
            "limitations": "The local advisor uses transparent rules and cannot infer causation or information absent from the dataset."}


def _openai_enhance(question: str, answer: dict[str, str], facts: dict[str, Any]) -> tuple[str | None, str | None]:
    api_key = _configured_api_key()
    if not api_key:
        return None, ""
    model = os.environ.get("OPENAI_MODEL", "gpt-6.3-astra")
    payload = {
        "model": model,
        "instructions": "You are a business intelligence analyst. Rewrite the supplied rule-based finding in clear concise language. Use only supplied facts and numbers. Do not add numbers, claim causation, invent customer traits, or call gross profit net profit. State limitations. Return plain text with finding, evidence, significance, recommendation and limitations.",
        "input": json.dumps({"question": question, "measured_answer": answer, "dataset_facts": facts}, ensure_ascii=False),
        "max_output_tokens": 500,
    }
    request = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            data = json.loads(response.read().decode("utf-8"))
        text = data.get("output_text")
        if not text:
            text = "\n".join(block.get("text", "") for item in data.get("output", []) for block in item.get("content", []) if block.get("type") == "output_text")
        if not text:
            return None, "OpenAI returned no text; displaying the local answer."
        return text.strip(), None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        return None, f"OpenAI request failed ({exc}); displaying the local answer."


def answer_question(question: str, transactions: pd.DataFrame, expenses: pd.DataFrame | None = None,
                    enhanced: bool = False) -> dict[str, Any]:
    local = local_answer(question, transactions, expenses)
    result: dict[str, Any] = {"local": local, "enhanced_text": None, "notice": None, "mode": "Local analytical rules"}
    if enhanced and _configured_api_key():
        safe_facts = {"valid_transaction_rows": int(len(valid_transactions(transactions))),
                      "date_min": str(pd.to_datetime(transactions.transaction_date).min().date()) if "transaction_date" in transactions and not transactions.empty else None,
                      "date_max": str(pd.to_datetime(transactions.transaction_date).max().date()) if "transaction_date" in transactions and not transactions.empty else None,
                      "total_revenue": float(transactions.revenue.sum()) if "revenue" in transactions else None}
        text, warning = _openai_enhance(question, local, safe_facts)
        if text:
            result.update({"enhanced_text": text, "mode": "OpenAI enhanced (grounded in local calculations)"})
        if warning:
            result["notice"] = warning
    elif enhanced:
        result["notice"] = "No OPENAI_API_KEY is configured; the local advisor is active."
    return result


def _configured_api_key() -> str:
    """Read a key from the process environment or Streamlit's secrets store."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except Exception:
        return ""
