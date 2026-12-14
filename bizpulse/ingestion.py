"""File ingestion, schema mapping, transparent cleaning and quality reports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd


SCHEMAS: dict[str, list[str]] = {
    "transactions": ["transaction_id", "transaction_date", "customer_id", "product_id", "product_name",
                     "category", "branch", "region", "quantity", "unit_price", "discount", "unit_cost",
                     "revenue", "cost", "profit"],
    "expenses": ["expense_id", "expense_date", "branch", "expense_category", "amount"],
    "customers": ["customer_id", "region"],
    "products": ["product_id", "product_name", "category", "unit_price", "unit_cost"],
    "branches": ["branch", "region"],
}
ALIASES: dict[str, tuple[str, ...]] = {
    "transaction_id": ("transaction id", "order id", "invoice", "invoice id", "invoice number", "txn id", "sale id", "receipt number"),
    "transaction_date": ("date", "order date", "sales date", "date sold", "sold at", "transaction time", "timestamp", "datetime", "purchase date", "invoice date"),
    "customer_id": ("customer", "client", "client id", "buyer id", "customer code", "customer number", "customer name", "buyer"),
    "product_id": ("sku", "item id", "product code", "item code", "stock keeping unit"),
    "product_name": ("product", "item", "item name", "description", "product title", "product description", "menu item"),
    "category": ("product category", "item category", "department", "product group", "product type"),
    "branch": ("store", "store id", "location", "outlet", "store name", "branch name", "shop", "shop name", "site"),
    "region": ("area", "territory", "market", "district", "sales region"),
    "quantity": ("qty", "units", "units sold", "quantity sold", "order quantity", "items sold", "volume"),
    "unit_price": ("price", "selling price", "unit selling price", "sale price", "retail price", "list price", "price per unit"),
    "discount": ("discount amount", "discount value", "discount applied", "markdown", "promotion amount"),
    "unit_cost": ("cost per unit", "unit purchase cost", "purchase price", "cost price", "buying price"),
    "revenue": ("sales", "sales revenue", "sales amount", "total sales", "net sales", "amount", "amount sold", "total revenue", "revenue amount", "line total", "line amount", "order total", "total amount", "net amount", "grand total", "extended price"),
    "cost": ("total cost", "cogs", "cost of goods sold", "extended cost"),
    "profit": ("gross profit", "margin amount", "profit amount"),
    "expense_id": ("expense id", "record id", "expense number"),
    "expense_date": ("date", "period", "month", "expense period", "expense date", "payment date"),
    "expense_category": ("expense type", "category", "account", "cost center", "expense account"),
    "amount": ("expense", "operating expense", "total expense", "expense amount", "value", "amount paid", "payment amount"),
}
DATE_FIELDS = {"transaction_date", "expense_date", "first_purchase_date"}
NUMERIC_FIELDS = {"quantity", "unit_price", "discount", "unit_cost", "revenue", "cost", "profit", "amount"}
ID_FIELDS = {"transaction_id", "customer_id", "product_id", "expense_id", "branch"}


def _parse_business_number(values: pd.Series) -> pd.Series:
    """Parse ordinary spreadsheet number formats such as $1,250 and (42.00)."""
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce")
    text = values.astype("string").str.strip()
    parenthesized = text.str.match(r"^\(.*\)$", na=False)
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.str.replace(r"[,\s$£€₹₨]", "", regex=True)
    text = text.str.replace(r"[^0-9eE.+-]", "", regex=True)
    parsed = pd.to_numeric(text, errors="coerce")
    parsed.loc[parenthesized & parsed.notna()] = -parsed.loc[parenthesized & parsed.notna()].abs()
    return parsed


def _normalise_header(value: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower())).strip()


def read_dataset(source: Any, filename: str | None = None, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read CSV/XLSX from a path, Streamlit upload or byte buffer."""
    name = filename or getattr(source, "name", None) or (str(source) if isinstance(source, (str, Path)) else "upload.csv")
    suffix = Path(name).suffix.lower()
    if hasattr(source, "getvalue"):
        payload = source.getvalue()
        stream: Any = BytesIO(payload)
    elif isinstance(source, (bytes, bytearray)):
        stream = BytesIO(source)
    else:
        stream = source
    if suffix == ".csv":
        try:
            return pd.read_csv(stream, sep=None, engine="python", encoding="utf-8-sig")
        except UnicodeDecodeError:
            if hasattr(stream, "seek"):
                stream.seek(0)
            return pd.read_csv(stream, sep=None, engine="python", encoding="cp1252")
    if suffix in {".xlsx", ".xlsm"}:
        return pd.read_excel(stream, sheet_name=sheet_name, engine="openpyxl")
    raise ValueError("Upload a CSV or Excel .xlsx/.xlsm file.")


def excel_sheets(source: Any) -> list[str]:
    """List worksheet names so the uploader can choose its source sheet."""
    stream = BytesIO(source.getvalue()) if hasattr(source, "getvalue") else BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    return list(pd.ExcelFile(stream, engine="openpyxl").sheet_names)


def _dataset_type_scores(columns: list[str], context: str = "") -> dict[str, int]:
    mappings = {role: suggest_mappings(columns, role) for role in SCHEMAS}
    scores = {role: sum(value is not None for value in mapped.values()) for role, mapped in mappings.items()}

    transaction = mappings["transactions"]
    transaction_core = bool(transaction.get("revenue")) or bool(transaction.get("quantity") and transaction.get("unit_price"))
    scores["transactions"] = (4 if transaction.get("transaction_date") else 0) + (5 if transaction_core else 0)
    scores["transactions"] += sum(bool(transaction.get(field)) for field in ("product_id", "product_name", "customer_id", "branch", "category"))

    expense = mappings["expenses"]
    context_text = _normalise_header(context)
    expense_hint = any("expense" in _normalise_header(column) or "operating cost" in _normalise_header(column) for column in columns)
    expense_hint = expense_hint or any(word in context_text for word in ("expense", "payables", "overhead"))
    scores["expenses"] = (4 if expense.get("expense_date") else 0) + (5 if expense.get("amount") else 0)
    scores["expenses"] += (1 if expense.get("expense_category") else 0) + (3 if expense_hint else 0)

    customers = mappings["customers"]
    scores["customers"] = (7 if customers.get("customer_id") else 0) + (1 if customers.get("region") else 0)
    products = mappings["products"]
    scores["products"] = (7 if products.get("product_id") else 0) + (2 if products.get("product_name") else 0)
    scores["products"] += sum(bool(products.get(field)) for field in ("category", "unit_price", "unit_cost"))
    branches = mappings["branches"]
    scores["branches"] = (7 if branches.get("branch") else 0) + (1 if branches.get("region") else 0)
    if any(word in context_text for word in ("sales", "sale", "order", "transaction", "pos")):
        scores["transactions"] += 3
    if any(word in context_text for word in ("customer", "client", "member")):
        scores["customers"] += 5
    if any(word in context_text for word in ("product", "catalog", "item list")):
        scores["products"] += 5
    if any(word in context_text for word in ("branch", "store list", "locations")):
        scores["branches"] += 5
    return scores


def infer_dataset_type(columns: list[str], context: str = "") -> str:
    """Infer the most likely uploaded data type from familiar business columns."""
    scores = _dataset_type_scores(columns, context=context)
    order = ("transactions", "expenses", "products", "customers", "branches")
    best = max(order, key=lambda role: scores[role])
    return best if scores[best] > 0 else "transactions"


def suggest_excel_sheet(source: Any) -> str | None:
    """Choose the worksheet with the strongest recognizable business schema."""
    sheets = excel_sheets(source)
    if not sheets:
        return None
    payload = source.getvalue() if hasattr(source, "getvalue") else source
    best_sheet, best_score = sheets[0], -1
    for sheet in sheets:
        header = pd.read_excel(BytesIO(payload), sheet_name=sheet, nrows=0, engine="openpyxl")
        scores = _dataset_type_scores([str(column) for column in header.columns], context=sheet)
        score = max(scores.values())
        if score > best_score:
            best_sheet, best_score = sheet, score
    return best_sheet


def suggest_mappings(columns: list[str], dataset_type: str = "transactions") -> dict[str, str | None]:
    """Suggest canonical fields by exact name or common business aliases."""
    if dataset_type not in SCHEMAS:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    lookup: dict[str, str] = {}
    for column in columns:
        lookup.setdefault(_normalise_header(column), str(column))
    suggestions: dict[str, str | None] = {}
    for canonical in SCHEMAS[dataset_type]:
        names = [canonical, *ALIASES.get(canonical, ())]
        match = next((lookup[_normalise_header(name)] for name in names if _normalise_header(name) in lookup), None)
        suggestions[canonical] = match
    return suggestions


def normalize_dataset(raw: pd.DataFrame, dataset_type: str = "transactions",
                      mapping: dict[str, str | None] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a separate mapped/typed frame and a quality report; source is not mutated."""
    if dataset_type not in SCHEMAS:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    source = raw.copy(deep=True)
    mapping = mapping or suggest_mappings(list(source.columns), dataset_type)
    chosen = {canonical: source_name for canonical, source_name in mapping.items()
              if source_name in source.columns}
    cleaned = source[[chosen[c] for c in chosen]].copy()
    cleaned.columns = list(chosen.keys())
    derived_fields: list[str] = []

    invalid_reasons = pd.Series("", index=cleaned.index, dtype="object")
    for field in DATE_FIELDS.intersection(cleaned.columns):
        original = cleaned[field].copy()
        parsed = pd.to_datetime(original, errors="coerce")
        bad = original.notna() & parsed.isna()
        if bad.any():
            invalid_reasons.loc[bad] = invalid_reasons.loc[bad].astype(str) + "invalid " + field + "; "
        cleaned[field] = parsed
    for field in NUMERIC_FIELDS.intersection(cleaned.columns):
        original = cleaned[field].copy()
        parsed = _parse_business_number(original)
        bad = original.notna() & parsed.isna()
        if bad.any():
            invalid_reasons.loc[bad] = invalid_reasons.loc[bad].astype(str) + "non-numeric " + field + "; "
        cleaned[field] = parsed
    for field in ID_FIELDS.intersection(cleaned.columns):
        cleaned[field] = cleaned[field].astype("string").str.strip()

    if dataset_type == "transactions":
        if "discount" not in cleaned.columns and "quantity" in cleaned.columns:
            cleaned["discount"] = 0.0
            derived_fields.append("discount (assumed 0 because no discount column was mapped)")
        if {"quantity", "unit_price"}.issubset(cleaned.columns) and "revenue" not in cleaned.columns:
            discount = cleaned["discount"] if "discount" in cleaned else 0.0
            cleaned["revenue"] = (cleaned["quantity"] * cleaned["unit_price"] - discount).round(2)
            derived_fields.append("revenue")
        elif {"quantity", "unit_price", "discount", "revenue"}.issubset(cleaned.columns):
            calculated = (cleaned["quantity"] * cleaned["unit_price"] - cleaned["discount"]).round(2)
            missing = cleaned["revenue"].isna() & calculated.notna()
            if missing.any():
                cleaned.loc[missing, "revenue"] = calculated.loc[missing]
                derived_fields.append("missing revenue values from quantity × unit_price − discount")
        if {"quantity", "unit_cost"}.issubset(cleaned.columns) and "cost" not in cleaned.columns:
            cleaned["cost"] = (cleaned["quantity"] * cleaned["unit_cost"]).round(2)
            derived_fields.append("cost")
        elif {"quantity", "unit_cost", "cost"}.issubset(cleaned.columns):
            calculated = (cleaned["quantity"] * cleaned["unit_cost"]).round(2)
            missing = cleaned["cost"].isna() & calculated.notna()
            if missing.any():
                cleaned.loc[missing, "cost"] = calculated.loc[missing]
                derived_fields.append("missing cost values from quantity × unit_cost")
        if {"revenue", "cost"}.issubset(cleaned.columns) and "profit" not in cleaned.columns:
            cleaned["profit"] = (cleaned["revenue"] - cleaned["cost"]).round(2)
            derived_fields.append("profit")
        elif {"revenue", "cost", "profit"}.issubset(cleaned.columns):
            calculated = (cleaned["revenue"] - cleaned["cost"]).round(2)
            missing = cleaned["profit"].isna() & calculated.notna()
            if missing.any():
                cleaned.loc[missing, "profit"] = calculated.loc[missing]
                derived_fields.append("missing profit values from revenue − cost")

    negative_fields = [field for field in ("quantity", "unit_price", "unit_cost", "revenue", "cost", "amount")
                       if field in cleaned.columns]
    negative_mask = pd.Series(False, index=cleaned.index)
    for field in negative_fields:
        negative_mask |= cleaned[field].lt(0).fillna(False)
    if dataset_type == "transactions" and "discount" in cleaned.columns:
        negative_mask |= cleaned["discount"].lt(0).fillna(False)
    if negative_mask.any():
        invalid_reasons.loc[negative_mask] = invalid_reasons.loc[negative_mask].astype(str) + "negative amount/quantity; "
    if dataset_type == "transactions" and "discount" in cleaned.columns and "quantity" in cleaned.columns and "unit_price" in cleaned.columns:
        too_large = cleaned["discount"] > cleaned["quantity"] * cleaned["unit_price"]
        invalid_reasons.loc[too_large.fillna(False)] = invalid_reasons.loc[too_large.fillna(False)].astype(str) + "discount exceeds gross sales; "

    cleaned["_invalid_reason"] = invalid_reasons.str.strip()
    duplicate_mask = source.duplicated(keep=False)
    duplicate_count = int(duplicate_mask.sum())
    cleaned["_duplicate_record"] = duplicate_mask.to_numpy()
    mapped_fields = [field for field in chosen if field in cleaned]
    missing = {field: int(cleaned[field].isna().sum()) for field in mapped_fields}
    denominator = int(cleaned.shape[0] * len(mapped_fields))
    missing_cells = sum(missing.values())
    completeness = max(0.0, 100 * (1 - missing_cells / denominator)) if denominator else 0.0
    invalid_count = int(cleaned["_invalid_reason"].ne("").sum())
    warnings: list[str] = []
    required = {"transactions": ["transaction_date"], "expenses": ["expense_date", "amount"],
                "customers": ["customer_id"], "products": ["product_id"], "branches": ["branch"]}[dataset_type]
    for column in required:
        if column not in cleaned:
            warnings.append(f"Required field '{column}' is not mapped.")
        elif cleaned[column].isna().all():
            warnings.append(f"Required field '{column}' has no usable values.")
    if dataset_type == "transactions" and not (
        ("revenue" in cleaned and cleaned["revenue"].notna().any())
        or ("quantity" in cleaned and "unit_price" in cleaned
            and cleaned["quantity"].notna().any() and cleaned["unit_price"].notna().any())
    ):
        warnings.append("Map a sales/revenue total, or both quantity and unit price, to calculate sales performance.")
    if invalid_count:
        warnings.append(f"{invalid_count:,} records contain values that require review; they are retained and flagged.")
    if duplicate_count:
        warnings.append(f"{duplicate_count:,} rows participate in duplicate records; no rows were removed.")
    missing_fields = [field for field, count in missing.items() if count]
    if missing_fields:
        warnings.append("Missing values found in: " + ", ".join(missing_fields[:8]) + ("…" if len(missing_fields) > 8 else "."))
    unmapped_source_columns = [str(col) for col in source.columns if col not in chosen.values()]
    if unmapped_source_columns:
        warnings.append("Unmapped source columns remain in the preserved raw file and are excluded from the mapped clean file: " + ", ".join(unmapped_source_columns[:8]) + ("…" if len(unmapped_source_columns) > 8 else "."))
    reconciliation_differences: dict[str, int] = {}
    if dataset_type == "transactions":
        checks = []
        if {"quantity", "unit_price", "discount", "revenue"}.issubset(cleaned.columns):
            checks.append(("revenue", (cleaned.quantity * cleaned.unit_price - cleaned.discount).round(2)))
        if {"quantity", "unit_cost", "cost"}.issubset(cleaned.columns):
            checks.append(("cost", (cleaned.quantity * cleaned.unit_cost).round(2)))
        if {"revenue", "cost", "profit"}.issubset(cleaned.columns):
            checks.append(("profit", (cleaned.revenue - cleaned.cost).round(2)))
        for field, calculated in checks:
            mismatch = (cleaned[field] - calculated).abs().gt(0.02) & cleaned[field].notna() & calculated.notna()
            count = int(mismatch.sum())
            if count:
                reconciliation_differences[field] = count
                warnings.append(f"{count:,} source {field} values do not reconcile to the standard formula; source values were retained.")
    if derived_fields:
        warnings.append("Derived fields/assumptions: " + ", ".join(derived_fields) + ".")
    quality = {
        "dataset_type": dataset_type,
        "total_records": int(len(source)),
        "missing_values": missing,
        "missing_cells": int(missing_cells),
        "duplicate_records": duplicate_count,
        "invalid_records": invalid_count,
        "completeness_pct": round(completeness, 2),
        "warnings": warnings,
        "unmapped_fields": [field for field in SCHEMAS[dataset_type] if field not in cleaned.columns],
        "mapped_fields": mapped_fields,
        "unmapped_source_columns": unmapped_source_columns,
        "derived_fields": derived_fields,
        "reconciliation_differences": reconciliation_differences,
    }
    return cleaned, quality
