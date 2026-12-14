from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from bizpulse.advisor import answer_question
from bizpulse.analytics import transaction_kpis
from bizpulse.reports import excel_export, pdf_export


SAMPLE = Path(__file__).resolve().parents[1] / "sample_data"


def test_bundled_demo_dataset_is_labeled_coherent_and_complete():
    transactions = pd.read_csv(SAMPLE / "demo_transactions.csv")
    customers = pd.read_csv(SAMPLE / "demo_customers.csv")
    products = pd.read_csv(SAMPLE / "demo_products.csv")
    branches = pd.read_csv(SAMPLE / "demo_branches.csv")
    expenses = pd.read_csv(SAMPLE / "demo_expenses.csv")
    assert len(transactions) == 8_000
    assert pd.to_datetime(transactions.transaction_date).dt.to_period("M").nunique() == 24
    assert customers.customer_id.nunique() >= 500
    assert products.product_id.nunique() >= 30
    assert branches.branch.nunique() >= 5
    assert np.allclose(transactions.revenue, transactions.quantity * transactions.unit_price - transactions.discount, atol=0.01)
    assert np.allclose(transactions.cost, transactions.quantity * transactions.unit_cost, atol=0.01)
    assert np.allclose(transactions.profit, transactions.revenue - transactions.cost, atol=0.01)
    assert not expenses.empty


def test_local_advisor_and_business_reports_return_real_outputs():
    transactions = pd.read_csv(SAMPLE / "demo_transactions.csv", parse_dates=["transaction_date"])
    expenses = pd.read_csv(SAMPLE / "demo_expenses.csv", parse_dates=["expense_date"])
    kpis = transaction_kpis(transactions, expenses)
    assert kpis["revenue"] == transactions.revenue.sum()
    assert kpis["gross_profit"] == transactions.profit.sum()
    assert kpis["operating_profit"] == transactions.profit.sum() - expenses.amount.sum()
    assert kpis["net_profit"] is None
    answer = answer_question("Which products generate the highest profit?", transactions)
    assert "finding" in answer["local"] and "evidence" in answer["local"] and "recommendation" in answer["local"]
    excel_bytes = excel_export(transactions.head(10), kpis, pd.DataFrame(), pd.DataFrame(), [], limitations=["Synthetic sample"])
    assert pd.ExcelFile(BytesIO(excel_bytes)).sheet_names == ["Executive KPIs", "Transactions", "Products", "Branches", "Insights", "Customers RFM", "Forecast", "Anomalies", "Limitations"]
    pdf_bytes = pdf_export("Test report", kpis, [], ["Synthetic sample"])
    assert pdf_bytes.startswith(b"%PDF-")
