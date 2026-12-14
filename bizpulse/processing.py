"""Transparent joins that enrich transactions from uploaded reference datasets."""

from __future__ import annotations

import pandas as pd

from .analytics import with_financial_fields


def _enrich_from_reference(frame: pd.DataFrame, reference: pd.DataFrame | None, key: str,
                           fields: list[str], label: str) -> tuple[pd.DataFrame, list[str]]:
    if reference is None or reference.empty or key not in frame or key not in reference:
        return frame, []
    available_fields = [field for field in fields if field in reference]
    if not available_fields:
        return frame, []
    ref = reference[[key, *available_fields]].copy()
    ref[key] = ref[key].astype("string").str.strip()
    ambiguous_mask = ref[key].notna() & ref[key].duplicated(keep=False)
    ambiguous_count = int(ref.loc[ambiguous_mask, key].nunique())
    ref = ref.loc[~ambiguous_mask & ref[key].notna()]
    left_keys = frame[key].astype("string").str.strip()
    joined = frame.copy()
    joined[key] = left_keys
    original_columns = set(joined.columns)
    joined = joined.merge(ref, on=key, how="left", validate="many_to_one", suffixes=("", "_reference"))
    filled: list[str] = []
    for field in available_fields:
        reference_field = f"{field}_reference" if field in original_columns else field
        if reference_field not in joined:
            continue
        if field in original_columns:
            target_missing = joined[field].isna()
            can_fill = target_missing & joined[reference_field].notna()
            if can_fill.any():
                joined.loc[can_fill, field] = joined.loc[can_fill, reference_field]
                filled.append(field)
            joined = joined.drop(columns=[reference_field])
        elif reference_field != field:
            joined = joined.rename(columns={reference_field: field})
        elif joined[field].notna().any():
            filled.append(field)
    notes = []
    if filled:
        notes.append(f"Filled missing transaction {label} fields from the uploaded reference data: {', '.join(filled)}. Existing transaction values were kept.")
    if ambiguous_count:
        notes.append(f"Ignored {ambiguous_count} ambiguous {label} reference keys with duplicate IDs; no first-match assumption was made.")
    return joined, notes


def enrich_transactions(transactions: pd.DataFrame, products: pd.DataFrame | None = None,
                        branches: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Fill absent transaction attributes from unique reference IDs, then derive missing totals."""
    if transactions.empty:
        return transactions.copy(), []
    result = transactions.copy()
    notes: list[str] = []
    result, product_notes = _enrich_from_reference(result, products, "product_id",
                                                   ["product_name", "category", "unit_price", "unit_cost"], "product")
    notes.extend(product_notes)
    result, branch_notes = _enrich_from_reference(result, branches, "branch", ["region"], "branch")
    notes.extend(branch_notes)
    before = result.copy()
    result = with_financial_fields(result)
    newly_calculated = [field for field in ("revenue", "cost", "profit")
                        if field in result and (field not in before or (before[field].isna() & result[field].notna()).any())]
    if newly_calculated:
        notes.append("Calculated missing transaction totals where the mapped quantity, reference price/cost and discount fields were sufficient: " + ", ".join(newly_calculated) + ".")
    return result, notes
