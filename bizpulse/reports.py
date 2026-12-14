"""CSV, Excel and PDF exports for the current filtered business view."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def csv_export(transactions: pd.DataFrame) -> bytes:
    return transactions.to_csv(index=False).encode("utf-8-sig")


def excel_export(transactions: pd.DataFrame, kpis: dict[str, Any], products: pd.DataFrame,
                 branches: pd.DataFrame, insights: list[dict[str, str]],
                 customers: pd.DataFrame | None = None, forecast: pd.DataFrame | None = None,
                 anomalies: pd.DataFrame | None = None, limitations: list[str] | None = None) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame([kpis]).to_excel(writer, sheet_name="Executive KPIs", index=False)
        transactions.to_excel(writer, sheet_name="Transactions", index=False)
        products.to_excel(writer, sheet_name="Products", index=False)
        branches.to_excel(writer, sheet_name="Branches", index=False)
        pd.DataFrame(insights).to_excel(writer, sheet_name="Insights", index=False)
        (customers if customers is not None else pd.DataFrame()).to_excel(writer, sheet_name="Customers RFM", index=False)
        (forecast if forecast is not None else pd.DataFrame()).to_excel(writer, sheet_name="Forecast", index=False)
        (anomalies if anomalies is not None else pd.DataFrame()).to_excel(writer, sheet_name="Anomalies", index=False)
        pd.DataFrame({"Data limitations": limitations or []}).to_excel(writer, sheet_name="Limitations", index=False)
    return output.getvalue()


def pdf_export(title: str, kpis: dict[str, Any], insights: list[dict[str, str]], limitations: list[str],
               customers: pd.DataFrame | None = None, forecast_summary: dict[str, Any] | None = None,
               anomaly_summary: dict[str, Any] | None = None, products: pd.DataFrame | None = None,
               branches: pd.DataFrame | None = None) -> bytes:
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=letter, rightMargin=42, leftMargin=42, topMargin=44, bottomMargin=42)
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Paragraph("BizPulse AI · Business Performance & Decision Intelligence", styles["Normal"]), Spacer(1, 14)]
    rows = [["Metric", "Value"]]
    for key in ("revenue", "cost", "gross_profit", "expenses", "operating_profit", "net_profit", "gross_margin_pct", "transactions", "units", "average_order_value", "active_customers"):
        value = kpis.get(key)
        if value is None: shown = "Unavailable"
        elif key.endswith("_pct"): shown = f"{value:,.1f}%"
        elif key in {"transactions", "active_customers"}: shown = f"{int(value):,}"
        else: shown = f"{value:,.2f}"
        rows.append([key.replace("_", " ").title(), shown])
    table = Table(rows, colWidths=[220, 190], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1F33")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                               ("PADDING", (0, 0), (-1, -1), 7)]))
    story += [table, Spacer(1, 16)]
    if products is not None and not products.empty:
        story.append(Paragraph("Product performance · top 5 by revenue", styles["Heading2"]))
        name_field = "product_name" if "product_name" in products else "product_id"
        product_rows = [["Product", "Revenue", "Gross profit", "Margin"]]
        for _, row in products.nlargest(5, "revenue").iterrows():
            product_rows.append([escape(str(row.get(name_field, "")))[:32], f"{row.get('revenue', 0):,.2f}",
                                 f"{row.get('gross_profit', 0):,.2f}" if pd.notna(row.get("gross_profit")) else "Unavailable",
                                 f"{row.get('margin_pct', 0):.1f}%" if pd.notna(row.get("margin_pct")) else "Unavailable"])
        product_table = Table(product_rows, colWidths=[190, 90, 90, 72], repeatRows=1)
        product_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1F33")),
                                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#CBD5E1")),
                                           ("FONTSIZE", (0, 0), (-1, -1), 8), ("PADDING", (0, 0), (-1, -1), 5)]))
        story += [product_table, Spacer(1, 12)]
    if branches is not None and not branches.empty:
        story.append(Paragraph("Branch comparisons", styles["Heading2"]))
        branch_rows = [["Branch", "Revenue", "Gross profit", "Transactions", "Growth"]]
        for _, row in branches.sort_values("revenue", ascending=False).head(8).iterrows():
            branch_rows.append([escape(str(row.get("branch", "")))[:24], f"{row.get('revenue', 0):,.2f}",
                                f"{row.get('gross_profit', 0):,.2f}" if pd.notna(row.get("gross_profit")) else "Unavailable",
                                f"{int(row.get('transactions', 0)):,}" if pd.notna(row.get("transactions")) else "Unavailable",
                                f"{row.get('growth_pct', 0):+.1f}%" if pd.notna(row.get("growth_pct")) else "Unavailable"])
        branch_table = Table(branch_rows, colWidths=[115, 90, 90, 75, 72], repeatRows=1)
        branch_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1F33")),
                                          ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .3, colors.HexColor("#CBD5E1")),
                                          ("FONTSIZE", (0, 0), (-1, -1), 8), ("PADDING", (0, 0), (-1, -1), 5)]))
        story += [branch_table, Spacer(1, 12)]
    story.append(Paragraph("Business insights", styles["Heading2"]))
    if insights:
        for item in insights:
            story.append(Paragraph(f"<b>{escape(str(item.get('priority','')))} · {escape(str(item.get('finding','')))}</b>", styles["BodyText"]))
            story.append(Paragraph(f"Evidence: {escape(str(item.get('evidence','')))}", styles["BodyText"]))
            story.append(Paragraph(f"Suggested action: {escape(str(item.get('action','')))}", styles["BodyText"]))
            story.append(Spacer(1, 8))
    else:
        story.append(Paragraph("No prioritized rule-based insights were triggered for this selection.", styles["BodyText"]))
    if customers is not None and not customers.empty and "segment" in customers:
        story.append(Paragraph("Customer insights", styles["Heading2"]))
        counts = customers.groupby("segment").agg(customers=("customer_id", "count"), revenue=("monetary", "sum")).sort_values("revenue", ascending=False)
        for segment, row in counts.iterrows():
            story.append(Paragraph(f"{segment}: {int(row.customers):,} customers; revenue {row.revenue:,.2f}.", styles["BodyText"]))
    if forecast_summary:
        story.append(Paragraph("Forecast results", styles["Heading2"]))
        story.append(Paragraph(f"Model: {forecast_summary.get('selected_model','Unavailable')}; holdout MAE {forecast_summary.get('mae','Unavailable')}; RMSE {forecast_summary.get('rmse','Unavailable')}; MAPE {forecast_summary.get('mape','Unavailable')}. Baseline comparison: {forecast_summary.get('baseline','Not available')}.", styles["BodyText"]))
    if anomaly_summary:
        story.append(Paragraph("Anomaly findings", styles["Heading2"]))
        story.append(Paragraph(f"{anomaly_summary.get('flagged',0)} of {anomaly_summary.get('assessed',0)} assessed records were flagged by Isolation Forest in the last selected analysis. Flags require investigation and are not proof of misconduct.", styles["BodyText"]))
    story.append(Paragraph("Data limitations", styles["Heading2"]))
    for item in limitations:
        story.append(Paragraph(f"• {escape(str(item))}", styles["BodyText"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Gross profit is not net profit. Forecast intervals, where shown in the app, are approximate. Anomaly flags require investigation and are not proof of misconduct.", styles["Italic"]))
    doc.build(story)
    return output.getvalue()
