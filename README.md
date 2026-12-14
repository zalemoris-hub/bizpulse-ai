# BizPulse AI

**Business Performance & Decision Intelligence Platform** — a local-first Streamlit application for sales, financial, product, customer and branch analytics.

The interface enforces a high-contrast light theme with navy text, white surfaces and teal accents, including when the browser or operating system prefers dark mode.

The bundled records are fictional and labeled **SYNTHETIC DEMONSTRATION DATA**. The sample includes 8,000 transactions across 24 calendar months, 650 anonymous customer IDs, 36 products, six branches and a separate operating-expense dataset. Source amounts reconcile by row:

```text
revenue = quantity × unit_price − discount
cost    = quantity × unit_cost
profit  = revenue − cost
```

## Install and run on Windows

Use Python 3.12 (Python 3.11 also works). If Python is not installed, install it from [python.org](https://www.python.org/downloads/windows/) and select **Add python.exe to PATH**, or install it from an elevated or standard PowerShell window where WinGet is available:

```powershell
winget install --id Python.Python.3.12 --exact
```

Close and reopen PowerShell, then run these commands from the project folder:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501** in your browser. Stop the local server with `Ctrl+C` in PowerShell.

If the `python` command is not recognized after installation, use the Python launcher instead:

```powershell
py -3.12 -m venv .venv
```

For macOS or Linux, use `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m streamlit run app.py`.

## OpenAI advisor (optional)

All dashboards, forecasts, anomaly detection and the rule-based advisor work without an API key. To enable OpenAI wording enhancement, copy `.env.example` to `.env` and set:

```text
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-6.3-astra
```

Restart Streamlit after changing `.env`. Keys are read from environment/Streamlit secrets and are never written to SQLite. OpenAI receives the question and summarized local results, not the uploaded source files. API usage may incur charges. In Streamlit Community Cloud, place the key in the app's **Secrets** settings as `OPENAI_API_KEY = "..."`; do not commit a key to GitHub.

## Demo and data workflow

The centered top navigation switches between **Home**, **About Us** and **Contact Us**; analytics and data tools stay in the sidebar. The Home page includes an interactive three-slide visual carousel. Use the top search bar to jump to a page or find text across active transaction, customer, product, branch and expense datasets; search results show up to 100 rows.

1. Start on **Home** for a brief introduction and active-dataset snapshot. The top navigation's **About Us** and **Contact Us** pages provide product details and a local contact form; submitted messages are saved in the local database, not emailed.
2. Open **Executive Overview** to see the labeled demo data.
3. Use date, branch, category and product filters; the cards, charts and tables use those selections.
4. Visit **Data Management** and upload the sales/order CSV or Excel workbook you already use. BizPulse suggests the most relevant worksheet and data type, then recognizes common headers such as `Order Date`, `Qty`, `Quantity Sold`, `Sales Revenue`, `SKU`, `Product`, `Customer` and `Store`. It can read common currency formats such as `$1,250.00` and accounting negatives such as `(42.00)`.
5. Review the detected columns and choose **Import and analyze this sheet** for a quick import. Open **Review or change column matches** only when a header was missed or matched incorrectly. A sales amount or both quantity and unit price are needed for sales calculations; a date is needed for trends, date filters and forecasting. Excel workbooks with multiple sheets are preselected to the sheet with the strongest recognizable business columns, and you can change the selection.
6. Check the quality report. Completeness is calculated over mapped columns; optional unmapped fields do not lower it. Raw uploads are preserved separately, mapped data is a separate file, and type conversions or derived financial fields are disclosed. Invalid rows are retained and flagged; analytics exclude flagged rows. A successful sales import opens Executive Overview automatically.
7. Upload customer, product, branch or expense files from the same screen when available; BizPulse detects their type and keeps the data separate. Add a sales/order sheet first to populate the sales dashboards.
8. Review **Sales Analytics**, **Financial Analysis**, **Product Intelligence**, **Customer Intelligence** and **Branch Performance**.
9. Run an evaluated forecast in **AI Forecasting**, or Isolation Forest from **Anomaly Detection**.
10. Ask a question in **AI Business Advisor**. Local analytical logic remains available with no API key.
11. Generate CSV, Excel or PDF files in **Reports & Exports**.
12. Use **Reset uploaded data and restore demonstration data** to clear app-owned upload files, saved configurations, report/analysis history and local contact requests, then restore the sample.

The home page's dashboard artwork is a bundled illustration. Any sample figures embedded in it are marked illustrative and are not calculated business results.

The sample data can be regenerated with:

```powershell
.\.venv\Scripts\python.exe -m bizpulse.demo --output sample_data
```

## Architecture

```text
app.py                    Streamlit UI and navigation
assets/                   Bundled BizPulse page illustrations
bizpulse/demo.py          Deterministic synthetic data generator
bizpulse/ingestion.py     CSV/XLSX reading, column mapping and quality checks
bizpulse/analytics.py     KPI, growth, ABC, RFM and branch calculations
bizpulse/forecasting.py   Seasonal baseline, exponential smoothing and random forest
bizpulse/anomalies.py     Isolation Forest at transaction/aggregate level
bizpulse/advisor.py       Evidence-first local rules and optional OpenAI enhancement
bizpulse/storage.py       SQLite records and separately stored raw/clean uploads
bizpulse/reports.py       CSV, XLSX and PDF output
sample_data/              Synthetic CSVs and multi-sheet Excel workbook
tests/                    Automated calculation and workflow tests
```

SQLite metadata and uploaded files are stored in `.bizpulse/` by default. Set `BIZPULSE_DATA_DIR` to a different writable directory to relocate them. API keys are not stored there. The active data is restored from saved uploads when the local app starts again.

## Tests

Run the automated suite from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests cover independent revenue/cost/profit reconciliation, margins, monthly growth, cleaning and validation, RFM, ABC, time-ordered forecast evaluation and Isolation Forest.

## Deploy to a public URL

The simplest demo deployment is Streamlit Community Cloud:

1. Create a GitHub account/repository and upload this project folder. Include `app.py`, `bizpulse/`, `assets/`, `sample_data/`, `requirements.txt` and this README. Do **not** upload `.env`, `.venv/` or `.bizpulse/`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and authorize access to the repository.
3. Choose **Create app**, select the repository and branch, set the entrypoint to `app.py`, and select Python 3.12 in advanced settings if prompted.
4. If using OpenAI, add `OPENAI_API_KEY = "..."` and optionally `OPENAI_MODEL = "gpt-6.3-astra"` in the deployment's Secrets settings.
5. Deploy. Community Cloud assigns a public `https://<your-app>.streamlit.app` URL.

Community Cloud builds dependencies from `requirements.txt` and expects the app source in GitHub. Its local filesystem is not guaranteed to persist. This app stores uploads and SQLite records on the local filesystem, so a public demo deployment can lose uploaded files and history when the hosting environment is recycled. For persistent public use, connect durable external storage/database and add access control before accepting business data. The current app has no login or tenant isolation; use synthetic data for a public demonstration.

## Analytical methods and limitations

- Existing uploaded revenue/cost/profit values are retained. Missing revenue is derived only from quantity, unit price and discount; missing cost only from quantity and unit cost; missing gross profit only from revenue and cost. Every displayed metric comes from the active selected records.
- Net profit is labeled unavailable unless a separate expense dataset exists. The app shows operating profit after the supplied expense records, not net profit, because omitted interest, tax or expense categories cannot be assumed.
- RFM uses relative quintile scores and anonymous IDs. K-Means standardizes log-scaled recency, frequency and monetary variables; cluster numbers have no intrinsic order.
- Forecasting uses a chronological holdout, compares a weekday seasonal-naive baseline with available models, and reports MAE, RMSE and MAPE only when actual values permit. The displayed error band is an approximate 1.96 × holdout RMSE, not a formal interval.
- Isolation Forest anomaly flags are investigation prompts, not evidence of fraud or misconduct. Peer/rolling medians provide context and are not causal explanations.
- The app does not include authentication, role permissions, multi-tenant separation, inventory inputs or a durable managed cloud database. Product and inventory features are only available when the relevant data is supplied.
- Excel upload reads the selected worksheet. Dates that cannot be parsed, nonnumeric metrics and negative/over-discount records are flagged; no rows are silently deleted.
