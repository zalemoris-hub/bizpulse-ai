from io import BytesIO

import pandas as pd

from bizpulse.ingestion import excel_sheets, normalize_dataset, read_dataset, suggest_mappings
from bizpulse.processing import enrich_transactions


def test_mapping_suggests_common_external_transaction_columns():
    columns = ["Order ID", "Order Date", "Customer", "SKU", "Qty", "Price", "Discount Amount", "Cost per Unit"]
    mapped = suggest_mappings(columns, "transactions")
    assert mapped["transaction_id"] == "Order ID"
    assert mapped["transaction_date"] == "Order Date"
    assert mapped["quantity"] == "Qty"
    assert mapped["unit_price"] == "Price"
    assert mapped["unit_cost"] == "Cost per Unit"


def test_cleaning_flags_invalid_rows_and_keeps_source_and_record_count():
    raw = pd.DataFrame({
        "Order Date": ["2025-01-01", "not-a-date", "2025-01-03"],
        "Qty": [2, 1, -1], "Price": [10, 5, 3], "Discount": [1, 0, 0],
    })
    raw_before = raw.copy(deep=True)
    mapping = {"transaction_date": "Order Date", "quantity": "Qty", "unit_price": "Price", "discount": "Discount"}
    cleaned, quality = normalize_dataset(raw, "transactions", mapping)
    assert len(cleaned) == len(raw)
    assert raw.equals(raw_before)
    assert quality["invalid_records"] == 2
    assert cleaned.loc[0, "revenue"] == 19
    assert cleaned.loc[1, "_invalid_reason"]
    assert "negative amount/quantity" in cleaned.loc[2, "_invalid_reason"]


def test_quality_report_detects_missing_and_duplicate_rows():
    raw = pd.DataFrame({"Date": ["2025-01-01", "2025-01-01"], "Revenue": [10, 10], "Store": ["A", "A"]})
    cleaned, quality = normalize_dataset(raw, "transactions", {"transaction_date": "Date", "revenue": "Revenue", "branch": "Store"})
    assert quality["duplicate_records"] == 2
    assert quality["invalid_records"] == 0
    assert quality["total_records"] == 2
    assert cleaned["_duplicate_record"].all()
    assert "transaction_id" in quality["unmapped_fields"]


def test_excel_sheet_selection_and_upload_reader():
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"Order Date": ["2025-01-01"], "Sales": [15]}).to_excel(writer, sheet_name="Transactions", index=False)
        pd.DataFrame({"Expense": [7]}).to_excel(writer, sheet_name="Expenses", index=False)
    payload = buffer.getvalue()
    assert excel_sheets(payload) == ["Transactions", "Expenses"]
    loaded = read_dataset(payload, filename="external.xlsx", sheet_name="Transactions")
    assert list(loaded.columns) == ["Order Date", "Sales"]
    assert loaded.loc[0, "Sales"] == 15


def test_reference_upload_enriches_only_missing_values_and_skips_ambiguous_ids():
    transactions = pd.DataFrame({
        "transaction_id": ["t1", "t2"], "transaction_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        "product_id": ["p1", "p2"], "product_name": ["Transaction label", None],
        "quantity": [2, 3], "discount": [1.0, 0.0], "branch": ["North", "North"],
    })
    products = pd.DataFrame({"product_id": ["p1", "p2", "p2"], "product_name": ["Catalog p1", "Catalog p2a", "Catalog p2b"],
                             "category": ["Food", "Drink", "Drink"], "unit_price": [10.0, 8.0, 9.0], "unit_cost": [5.0, 4.0, 4.5]})
    branches = pd.DataFrame({"branch": ["North"], "region": ["Central"]})
    enriched, notes = enrich_transactions(transactions, products, branches)
    assert len(enriched) == 2
    assert enriched.loc[0, "product_name"] == "Transaction label"
    assert enriched.loc[0, "revenue"] == 19.0
    assert enriched.loc[0, "cost"] == 10.0
    assert enriched.loc[0, "region"] == "Central"
    assert pd.isna(enriched.loc[1, "unit_price"])
    assert any("ambiguous product reference keys" in note for note in notes)
    assert any("Calculated missing transaction totals" in note for note in notes)
