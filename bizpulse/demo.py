"""Reproducible synthetic demonstration data for BizPulse AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION DATA"
DEMO_START = "2025-01-01"
DEMO_END = "2026-12-14"
TRANSACTION_COUNT = 8_000


def build_demo_data(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Create a coherent, deterministic, fictional retail/restaurant dataset."""
    rng = np.random.default_rng(seed)
    branch_names = ["Harbor", "Midtown", "North Market", "Riverside", "Old Town", "West End"]
    branch_regions = ["Coastal", "Central", "Northern", "Riverside", "Central", "Western"]
    branch_weights = np.array([0.22, 0.20, 0.17, 0.16, 0.14, 0.11])
    branches = pd.DataFrame({
        "branch": branch_names,
        "region": branch_regions,
        "synthetic_branch_index": ["A", "B", "C", "D", "E", "F"],
    })

    category_specs = {
        "Prepared Meals": (12.5, 0.30),
        "Beverages": (5.4, 0.25),
        "Bakery": (7.2, 0.33),
        "Pantry": (9.8, 0.39),
        "Home Goods": (18.5, 0.47),
        "Personal Care": (11.4, 0.42),
    }
    products_rows = []
    for cat_idx, (category, (base_price, margin)) in enumerate(category_specs.items()):
        for item_idx in range(6):
            product_id = f"P{cat_idx + 1:02d}{item_idx + 1:02d}"
            # Scale the unit price to a plausible small multi-branch retail ticket.
            price = round(base_price * 5 * (0.68 + item_idx * 0.13) * float(rng.uniform(0.93, 1.08)), 2)
            unit_cost = round(price * (1 - margin) * float(rng.uniform(0.92, 1.08)), 2)
            products_rows.append({
                "product_id": product_id,
                "product_name": f"{category.split()[0]} Item {item_idx + 1:02d}",
                "category": category,
                "unit_price": price,
                "unit_cost": unit_cost,
            })
    products = pd.DataFrame(products_rows)

    customer_count = 650
    customers = pd.DataFrame({
        "customer_id": [f"C{i:04d}" for i in range(1, customer_count + 1)],
        "region": rng.choice(branch_regions, customer_count),
    })

    all_days = pd.date_range(DEMO_START, DEMO_END, freq="D")
    # A mild annual seasonality, weekend uplift, gradual growth, and a holiday bump.
    day_weights = []
    for day in all_days:
        annual = 1 + 0.18 * np.sin(2 * np.pi * (day.day_of_year - 35) / 365.25)
        month = 1.23 if day.month in (11, 12) else (1.10 if day.month in (5, 6) else 1.0)
        weekend = 1.17 if day.day_of_week >= 5 else 0.94
        trend = 0.84 + 0.32 * ((day - all_days[0]).days / max(1, (all_days[-1] - all_days[0]).days))
        day_weights.append(max(0.1, annual * month * weekend * trend))
    day_weights = np.asarray(day_weights, dtype=float)
    day_weights /= day_weights.sum()
    transaction_days = rng.choice(all_days.to_numpy(), size=TRANSACTION_COUNT, p=day_weights)

    product_ids = products["product_id"].to_numpy()
    product_popularity = np.array([1.6 if p % 6 in (0, 1) else 0.8 + 0.08 * p for p in range(36)], dtype=float)
    product_popularity /= product_popularity.sum()
    product_positions = rng.choice(np.arange(len(products)), TRANSACTION_COUNT, p=product_popularity)
    chosen_products = products.iloc[product_positions].reset_index(drop=True)

    # Some customers are repeat-heavy; probabilities follow a long-tail distribution.
    customer_weights = 1 / np.power(np.arange(1, customer_count + 1), 0.72)
    customer_weights /= customer_weights.sum()
    customer_ids = rng.choice(customers["customer_id"].to_numpy(), TRANSACTION_COUNT, p=customer_weights)
    branch_positions = rng.choice(len(branch_names), TRANSACTION_COUNT, p=branch_weights)
    branch_values = np.asarray(branch_names)[branch_positions]
    region_lookup = dict(zip(branch_names, branch_regions))

    quantities = rng.choice([1, 2, 3, 4, 5], TRANSACTION_COUNT, p=[0.48, 0.25, 0.14, 0.08, 0.05])
    unit_prices = chosen_products["unit_price"].to_numpy(dtype=float)
    unit_costs = chosen_products["unit_cost"].to_numpy(dtype=float)
    discount_rates = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], TRANSACTION_COUNT,
                                p=[0.57, 0.18, 0.14, 0.08, 0.03])
    discounts = np.round(quantities * unit_prices * discount_rates, 2)
    # A small set of deliberately unusual, but arithmetically valid, records.
    unusual = rng.choice(TRANSACTION_COUNT, 14, replace=False)
    quantities[unusual[:7]] = rng.integers(9, 17, size=7)
    discounts[unusual[7:]] = np.round(quantities[unusual[7:]] * unit_prices[unusual[7:]] * 0.45, 2)
    revenues = np.round(quantities * unit_prices - discounts, 2)
    costs = np.round(quantities * unit_costs, 2)
    profits = np.round(revenues - costs, 2)

    transactions = pd.DataFrame({
        "transaction_id": [f"T{i:06d}" for i in range(1, TRANSACTION_COUNT + 1)],
        "transaction_date": pd.to_datetime(transaction_days),
        "customer_id": customer_ids,
        "product_id": product_ids[product_positions],
        "product_name": chosen_products["product_name"].to_numpy(),
        "category": chosen_products["category"].to_numpy(),
        "branch": branch_values,
        "region": [region_lookup[b] for b in branch_values],
        "quantity": quantities.astype(int),
        "unit_price": unit_prices,
        "discount": discounts,
        "unit_cost": unit_costs,
        "revenue": revenues,
        "cost": costs,
        "profit": profits,
    }).sort_values(["transaction_date", "transaction_id"]).reset_index(drop=True)

    # Expenses are monthly by branch and expense class; two visible spikes are intentional.
    expense_rows = []
    for month in pd.date_range("2025-01-01", "2026-12-01", freq="MS"):
        for branch_idx, branch in enumerate(branch_names):
            scale = [1.22, 1.13, 1.03, 0.98, 0.91, 0.84][branch_idx]
            base = {"Payroll": 1_050, "Rent": 410, "Utilities": 120, "Marketing": 145, "Other": 85}
            for expense_category, amount in base.items():
                seasonal = 1.35 if expense_category == "Marketing" and month.month in (11, 12) else 1.0
                noise = float(rng.normal(1, 0.075))
                spike = 2.8 if month == pd.Timestamp("2026-03-01") and branch == "Harbor" and expense_category == "Utilities" else 1.0
                expense_rows.append({
                    "expense_id": f"E{len(expense_rows) + 1:05d}",
                    "expense_date": month + pd.Timedelta(days=14),
                    "branch": branch,
                    "expense_category": expense_category,
                    "amount": round(amount * scale * seasonal * noise * spike, 2),
                })
    expenses = pd.DataFrame(expense_rows)
    return {
        "transactions": transactions,
        "customers": customers,
        "products": products,
        "branches": branches,
        "expenses": expenses,
    }


def write_demo_data(output_dir: str | Path, seed: int = 42) -> dict[str, Path]:
    """Write the labeled synthetic CSVs and a multi-sheet Excel workbook."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    data = build_demo_data(seed)
    paths: dict[str, Path] = {}
    for name, frame in data.items():
        path = folder / f"demo_{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path
    workbook = folder / "bizpulse_demo_workbook.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        for name, frame in data.items():
            frame.to_excel(writer, sheet_name=name.title(), index=False)
    paths["workbook"] = workbook
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=SYNTHETIC_LABEL)
    parser.add_argument("--output", default="sample_data", help="Output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = write_demo_data(args.output, args.seed)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
