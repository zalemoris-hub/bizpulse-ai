"""BizPulse AI — business performance and decision intelligence platform."""

from __future__ import annotations

import base64
import html
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from bizpulse.advisor import _configured_api_key, answer_question, automated_insights
from bizpulse.analytics import (
    abc_classification,
    aggregate_sales,
    branch_performance,
    customer_clusters,
    filter_transactions,
    monthly_growth,
    product_performance,
    rfm_analysis,
    transaction_kpis,
    valid_transactions,
)
from bizpulse.anomalies import detect_anomalies
from bizpulse.demo import SYNTHETIC_LABEL, build_demo_data, write_demo_data
from bizpulse.forecasting import forecast_revenue
from bizpulse.ingestion import (SCHEMAS, excel_sheets, infer_dataset_type, normalize_dataset,
                                read_dataset, suggest_excel_sheet, suggest_mappings)
from bizpulse.processing import enrich_transactions
from bizpulse.reports import csv_export, excel_export, pdf_export
from bizpulse.storage import (
    DATA_HOME,
    init_db,
    list_configs,
    list_report_history,
    load_active_datasets,
    read_saved_report,
    reset_demo_environment,
    save_config,
    save_analysis_history,
    save_contact_request,
    save_dataset,
    save_report_history,
)


ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_data"
ASSET_DIR = ROOT / "assets"
NAVIGATION = [
    "Home", "About Us", "Contact Us", "Executive Overview", "Sales Analytics", "Financial Analysis", "Product Intelligence",
    "Customer Intelligence", "Branch Performance", "AI Forecasting", "Anomaly Detection",
    "AI Business Advisor", "Reports & Exports", "Data Management",
]
PUBLIC_NAVIGATION = ["Home", "About Us", "Contact Us"]
SIDEBAR_NAVIGATION = [page for page in NAVIGATION if page not in PUBLIC_NAVIGATION]
PAGE_SEARCH_ALIASES = {
    "home": "Home", "about": "About Us", "contact": "Contact Us", "overview": "Executive Overview",
    "sales": "Sales Analytics", "revenue": "Sales Analytics", "financial": "Financial Analysis",
    "profit": "Financial Analysis", "product": "Product Intelligence", "customer": "Customer Intelligence",
    "branch": "Branch Performance", "forecast": "AI Forecasting", "anomaly": "Anomaly Detection",
    "advisor": "AI Business Advisor", "reports": "Reports & Exports", "data": "Data Management",
}
PALETTE = {"navy": "#0B1F33", "teal": "#14B8A6", "blue": "#3B82F6", "gold": "#F59E0B",
           "red": "#EF4444", "muted": "#64748B", "grid": "#E2E8F0"}

st.set_page_config(page_title="BizPulse AI | Decision Intelligence", page_icon="📊", layout="wide",
                   initial_sidebar_state="auto")
load_dotenv(ROOT / ".env")


def inject_styles() -> None:
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { color-scheme:light; --bp-navy:#0B1F33; --bp-teal:#0F766E; --bp-ink:#102A43; --bp-muted:#536578; --bp-border:#D5E0E8; }
      html, body, [class*="css"] { font-family:'DM Sans', sans-serif; color:var(--bp-ink); }
      html, body, [data-testid="stAppViewContainer"], .stApp { background:#F3F6F9; color:#102A43; }
      [data-testid="stMain"], [data-testid="stMainBlockContainer"] { color:#102A43; }
      [data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stWidgetLabel"],
      [data-testid="stMain"] [data-testid="stMarkdownContainer"] { color:#263B50; }
      [data-testid="stSidebar"] { background:linear-gradient(180deg,#0B1F33 0%,#102A43 100%); border-right:1px solid #1e3a54; }
      [data-testid="stSidebar"] * { color:#E7F0F7; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius:9px; padding:7px 9px; margin:2px 0; transition:background .15s ease; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#163955; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#155E63; box-shadow:inset 3px 0 #5EEAD4; }
      [data-testid="stHeader"] { background:rgba(243,246,249,.96); }
      .block-container { max-width:1500px; width:100%; min-width:0; padding-top:2.5rem; padding-bottom:3rem; }
      [data-testid="stMainBlockContainer"], [data-testid="stHorizontalBlock"], [data-testid="stColumn"] { min-width:0; }
      h1,h2,h3,h4 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:#0B1F33!important; }
      h1 { font-size:2rem!important; font-weight:800!important; }
      h2 { font-size:1.35rem!important; font-weight:750!important; }
      h3 { font-size:1.05rem!important; font-weight:700!important; }
      [data-testid="stMetric"] { background:white; border:1px solid #E5ECF2; border-radius:14px; padding:18px 18px 14px; box-shadow:0 2px 7px rgba(11,31,51,.035); min-height:118px; }
      [data-testid="stMetricLabel"] { color:#536578!important; font-weight:600; }
      [data-testid="stMetricValue"] { font-family:'Manrope',sans-serif; color:#0B1F33!important; font-size:1.6rem; }
      [data-testid="stMetricDelta"] { font-size:.78rem; }
      [data-testid="stDataFrame"] { border:1px solid #E5ECF2; border-radius:12px; overflow:hidden; }
      [data-testid="stPlotlyChart"] { background:white; border:1px solid #E5ECF2; border-radius:14px; padding:8px; box-shadow:0 2px 7px rgba(11,31,51,.025); }
      .bp-brand { font-family:'Manrope',sans-serif; font-weight:800; letter-spacing:-.05em; font-size:1.5rem; color:white; }
      .bp-brand span { color:#2DD4BF; }
      .bp-subbrand { color:#9FB4C7; font-size:.75rem; margin-top:-5px; margin-bottom:20px; }
      .bp-eyebrow { color:#0B6E66!important; font-weight:700; letter-spacing:.12em; text-transform:uppercase; font-size:.69rem; }
      .bp-pill { display:inline-block; padding:5px 10px; border-radius:999px; background:#DFF7F3; color:#0F766E; font-size:.72rem; font-weight:700; letter-spacing:.03em; }
      .bp-card { background:white; padding:17px 19px; border:1px solid #E5ECF2; border-radius:14px; margin:7px 0; box-shadow:0 2px 7px rgba(11,31,51,.025); }
      .bp-card-title { font-weight:700; color:#102A43; margin-bottom:5px; }
      .bp-muted { color:#536578!important; font-size:.9rem; }
      .bp-small { font-size:.79rem; color:#536578!important; }
      .bp-hero { background:linear-gradient(125deg,#0B1F33 0%,#123B52 58%,#0F766E 100%); color:#F8FAFC; padding:30px 32px; border-radius:22px; box-shadow:0 18px 42px rgba(11,31,51,.16); }
      .bp-hero h1 { color:#FFFFFF!important; font-size:2.35rem!important; line-height:1.12; margin:.5rem 0 .8rem; }
      .bp-hero p { color:#DCE9F1!important; font-size:1.03rem; line-height:1.65; max-width:620px; }
      .bp-hero .bp-eyebrow { color:#8DE7D9!important; }
      .bp-illustration { display:block; width:100%; height:auto; border-radius:18px; }
      .bp-illustration-note { color:#64748B; font-size:.72rem; text-align:center; margin-top:5px; }
      .bp-feature { height:100%; min-height:164px; background:#FFFFFF; padding:19px; border:1px solid #E5ECF2; border-radius:15px; box-shadow:0 3px 12px rgba(11,31,51,.04); }
      .bp-feature-icon { font-size:1.35rem; margin-bottom:10px; }
      .bp-feature h3 { margin:.1rem 0 .45rem; }
      .bp-step { height:100%; padding:20px; background:#E9F4F3; border:1px solid #D2EAE6; border-radius:14px; }
      .bp-step-number { display:inline-grid; place-items:center; width:30px; height:30px; border-radius:50%; color:#FFFFFF; background:#0F766E; font-weight:800; margin-bottom:10px; }
      .bp-feature, .bp-step, [data-testid="stMetric"] { transition:transform .2s ease, box-shadow .2s ease, border-color .2s ease; }
      .bp-feature:hover, .bp-step:hover, [data-testid="stMetric"]:hover { transform:translateY(-3px); border-color:#9FD6CE; box-shadow:0 12px 24px rgba(11,31,51,.10); }
      .bp-carousel-card { background:linear-gradient(145deg,#FFFFFF 0%,#F1F8F7 100%); border:1px solid #DCE9ED; border-radius:18px; padding:18px; box-shadow:0 10px 28px rgba(11,31,51,.07); }
      .bp-carousel-kicker { color:#0F766E; font-size:.68rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:7px; }
      .bp-carousel-title { color:#0B1F33; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.2rem; margin-bottom:4px; }
      .bp-carousel-copy { color:#536578; font-size:.86rem; line-height:1.5; margin-bottom:12px; }
      .bp-carousel-visual { transition:transform .35s ease, filter .35s ease; }
      .bp-carousel-visual { animation:bp-slide-in .4s ease both; }
      .bp-carousel-visual:hover { transform:translateY(-3px) scale(1.012); filter:drop-shadow(0 10px 13px rgba(11,31,51,.13)); }
      .st-key-home_carousel { background:linear-gradient(145deg,#FFFFFF 0%,#F1F8F7 100%); border:1px solid #DCE9ED; border-radius:18px; padding:18px; box-shadow:0 10px 28px rgba(11,31,51,.07); transition:transform .2s ease, box-shadow .2s ease; }
      .st-key-home_carousel:hover { transform:translateY(-2px); box-shadow:0 15px 30px rgba(11,31,51,.11); }
      .bp-topnav-caption { text-align:center; color:#64748B; font-size:.67rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin:0 0 5px; }
      .bp-search-label { color:#536578; font-size:.78rem; font-weight:700; }
      [data-testid="stMain"] [data-testid="stButton"] button { transition:transform .16s ease, box-shadow .16s ease, background .16s ease; }
      [data-testid="stMain"] [data-testid="stButton"] button:hover { transform:translateY(-1px); box-shadow:0 5px 14px rgba(11,31,51,.10); }
      .st-key-topnav_home button, .st-key-topnav_about button, .st-key-topnav_contact button { width:100%; font-weight:700; }
      .st-key-responsive_navigation { display:none; }
      @keyframes bp-slide-in { from { opacity:0; transform:translateX(10px) scale(.99); } to { opacity:1; transform:translateX(0) scale(1); } }
      @keyframes bp-sidebar-enter { from { opacity:.75; transform:translateX(-16px); } to { opacity:1; transform:translateX(0); } }
      .st-key-brand_home button { width:100%; text-align:left; justify-content:flex-start; border:0!important; background:transparent!important; color:#FFFFFF!important; padding:4px 0 0!important; font-family:'Manrope',sans-serif; font-size:1.42rem; font-weight:800; letter-spacing:-.045em; }
      .st-key-brand_home button:hover { color:#8DE7D9!important; }
      [data-testid="stMain"] a { color:#0F766E; }
      [data-testid="stMain"] [data-baseweb="input"], [data-testid="stMain"] [data-baseweb="select"] > div,
      [data-testid="stMain"] textarea, [data-testid="stMain"] input { background-color:#FFFFFF!important; color:#102A43!important; }
      [data-testid="stMain"] [data-baseweb="input"], [data-testid="stMain"] [data-baseweb="select"] > div,
      [data-testid="stMain"] textarea { border-color:#A8BAC8!important; }
      [data-testid="stMain"] [data-baseweb="select"] [role="combobox"], [data-testid="stMain"] [data-baseweb="select"] span { color:#102A43!important; }
      [data-testid="stMain"] [data-testid="stFileUploader"] { background:#FFFFFF; border:1px dashed #8AA4B8; border-radius:12px; }
      [data-testid="stMain"] [data-testid="stButton"] button { color:#102A43; background:#FFFFFF; border:1px solid #A8BAC8; border-radius:9px; }
      [data-testid="stMain"] [data-testid="stButton"] button:hover { color:#0B1F33; border-color:#0F766E; background:#F0FAF8; }
      [data-testid="stMain"] [data-testid="stButton"] button[kind="primary"] { color:#FFFFFF!important; -webkit-text-fill-color:#FFFFFF!important; background:#0F766E; border:0; border-radius:9px; font-weight:700; }
      [data-testid="stMain"] [data-testid="stButton"] button[kind="primary"] *, [data-testid="stMain"] [data-testid="stFormSubmitButton"] button * { color:#FFFFFF!important; -webkit-text-fill-color:#FFFFFF!important; }
      [data-testid="stMain"] [data-testid="stFormSubmitButton"] button { color:#FFFFFF!important; -webkit-text-fill-color:#FFFFFF!important; background:#0F766E; border:0; border-radius:9px; font-weight:700; }
      [data-testid="stMain"] [data-testid="stButton"] button[kind="primary"]:hover { color:#FFFFFF; background:#115E59; }
      [data-testid="stMain"] [data-testid="stAlert"] { color:#102A43; border-radius:10px; }
      .bp-divider { border:0; border-top:1px solid #E2E8F0; margin:1rem 0; }
      @media (max-width: 850px) {
        [data-testid="stSidebar"] {
          display:block!important; position:fixed!important; inset:0 auto 0 0!important;
          width:min(86vw,300px)!important; max-width:calc(100vw - 2.5rem)!important; height:100dvh!important;
          z-index:1000000!important; transform:translateX(-105%); visibility:hidden;
          transition:transform .24s cubic-bezier(.2,.75,.25,1), visibility .24s linear;
          box-shadow:none; will-change:transform;
        }
        [data-testid="stSidebar"][data-collapsed="false"] {
          transform:translateX(0); visibility:visible; box-shadow:18px 0 42px rgba(11,31,51,.24);
          animation:bp-sidebar-enter .24s cubic-bezier(.2,.75,.25,1) both;
        }
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] { height:100dvh!important; overflow-y:auto!important; }
        [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] { display:flex!important; justify-content:flex-end; padding:.25rem .5rem; }
        [data-testid="stSidebar"] button[aria-label="Collapse sidebar"] { width:42px!important; height:42px!important; border:1px solid rgba(231,240,247,.25)!important; border-radius:11px!important; background:#15354F!important; }
        [data-testid="stSidebar"] button[aria-label="Collapse sidebar"]:hover { background:#1D4A65!important; }
        button[aria-label="Expand sidebar"] {
          width:42px!important; height:42px!important; margin:.45rem!important; border:1px solid #D5E0E8!important;
          border-radius:12px!important; background:#FFFFFF!important; color:#0B1F33!important;
          box-shadow:0 4px 14px rgba(11,31,51,.12)!important; transition:transform .18s ease, box-shadow .18s ease;
        }
        button[aria-label="Expand sidebar"]:hover { transform:translateY(-1px); box-shadow:0 7px 18px rgba(11,31,51,.17)!important; }
        [data-testid="stMain"] { width:100%!important; min-width:0!important; }
        .block-container { max-width:100%; padding:4.5rem 1rem 2rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap:wrap!important; gap:.75rem!important; width:100%; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex:1 1 calc(50% - .75rem)!important; min-width:0!important; width:auto!important; }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) { flex-wrap:wrap!important; }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] { flex:1 1 calc(50% - .5rem)!important; min-width:0!important; }
        [data-testid="stHorizontalBlock"]:has(.st-key-topnav_home) { flex-wrap:nowrap!important; gap:.35rem!important; }
        [data-testid="stHorizontalBlock"]:has(.st-key-topnav_home) > [data-testid="stColumn"] { flex:1 1 0!important; min-width:0!important; }
        [data-testid="stHorizontalBlock"]:has(.st-key-topnav_home) > [data-testid="stColumn"]:first-child,
        [data-testid="stHorizontalBlock"]:has(.st-key-topnav_home) > [data-testid="stColumn"]:last-child { display:none!important; }
        .st-key-topnav_home button, .st-key-topnav_about button, .st-key-topnav_contact button { padding:.48rem .2rem!important; font-size:.8rem!important; white-space:nowrap!important; }
        .st-key-responsive_navigation { display:block!important; margin:.15rem 0 .7rem; }
        .st-key-responsive_navigation [data-baseweb="select"] > div { min-height:44px; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] { flex-wrap:nowrap!important; gap:.5rem!important; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { min-width:0!important; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child { flex:1 1 auto!important; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child { flex:0 0 110px!important; }
        .st-key-home_carousel [data-testid="stHorizontalBlock"]:has(.st-key-carousel_previous) { flex-wrap:nowrap!important; gap:.35rem!important; }
        .st-key-home_carousel [data-testid="stHorizontalBlock"]:has(.st-key-carousel_previous) > [data-testid="stColumn"] { flex:1 1 0!important; min-width:0!important; }
        [data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stTable"] { max-width:100%; }
        [data-testid="stPlotlyChart"] iframe, [data-testid="stPlotlyChart"] > div { max-width:100%!important; }
        [data-testid="stMetric"] { min-height:102px; padding:13px 13px 10px; }
        [data-testid="stMetricValue"] { font-size:1.35rem; }
        h1 { font-size:1.65rem!important; }
        .bp-hero { padding:24px; }
        .bp-hero h1 { font-size:2rem!important; }
      }
      @media (max-width: 480px) {
        .block-container { padding:4.5rem .72rem 1.5rem; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex:1 1 100%!important; min-width:0!important; }
        [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] { flex:1 1 calc(50% - .4rem)!important; min-width:0!important; }
        [data-testid="stHorizontalBlock"]:has(.st-key-topnav_home) > [data-testid="stColumn"] { flex:1 1 0!important; min-width:0!important; }
        .st-key-home_carousel [data-testid="stHorizontalBlock"]:has(.st-key-carousel_previous) { flex-wrap:nowrap!important; gap:.35rem!important; }
        .st-key-home_carousel [data-testid="stHorizontalBlock"]:has(.st-key-carousel_previous) > [data-testid="stColumn"] { flex:1 1 0!important; min-width:0!important; }
        .st-key-topnav_home button, .st-key-topnav_about button, .st-key-topnav_contact button { font-size:.74rem!important; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child { flex:1 1 auto!important; }
        [data-testid="stForm"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child { flex:0 0 86px!important; }
        [data-testid="stMetric"] { min-height:94px; padding:12px 10px 9px; }
        [data-testid="stMetricValue"] { font-size:1.2rem; }
        [data-testid="stMetricLabel"] { font-size:.78rem; }
        .bp-hero { padding:20px 18px; border-radius:17px; }
        .bp-hero h1 { font-size:1.7rem!important; }
        .bp-hero p { font-size:.94rem; }
        .bp-feature, .bp-step, .bp-card { padding:15px; }
        [data-testid="stPlotlyChart"] { padding:3px; }
      }
      @media (prefers-reduced-motion: reduce) {
        [data-testid="stSidebar"], [data-testid="stSidebar"][data-collapsed="false"],
        button[aria-label="Expand sidebar"] { animation:none!important; transition:none!important; }
      }
    </style>
    """, unsafe_allow_html=True)


def money(value: Any, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def pct(value: Any) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):+.1f}%"


def base_layout() -> None:
    with st.sidebar:
        if st.button("BizPulse AI  /  Decision Intelligence", key="brand_home", help="Go to the BizPulse AI home page"):
            st.session_state.pending_navigation = "Home"
            st.rerun()
        st.markdown('<div class="bp-subbrand">BUSINESS PERFORMANCE, MADE CLEAR</div>', unsafe_allow_html=True)
        st.markdown('<div class="bp-eyebrow" style="color:#74D4C7">WORKSPACE</div>', unsafe_allow_html=True)
        st.radio("Navigation", SIDEBAR_NAVIGATION, label_visibility="collapsed", key="workspace_page",
                 on_change=sync_workspace_page)
        st.markdown('<hr class="bp-divider" style="border-color:#25435E">', unsafe_allow_html=True)
        st.caption("Decision intelligence for growing businesses")
        st.markdown("<div class='bp-small' style='color:#8EA6BA'>BizPulse AI · v1.0.0</div>", unsafe_allow_html=True)


def sync_workspace_page() -> None:
    st.session_state.active_page = st.session_state.workspace_page
    st.session_state.global_search_result = None
    st.session_state.global_search_input = ""


def sync_responsive_page() -> None:
    selected = st.session_state.get("responsive_navigation")
    if selected in NAVIGATION:
        st.session_state.active_page = selected
        if selected in SIDEBAR_NAVIGATION:
            st.session_state.workspace_page = selected
        st.session_state.global_search_result = None
        st.session_state.global_search_input = ""


def ensure_sample_files() -> None:
    if not (SAMPLE_DIR / "demo_transactions.csv").exists():
        write_demo_data(SAMPLE_DIR)


def load_demo_data() -> dict[str, pd.DataFrame]:
    ensure_sample_files()
    data = {name: pd.read_csv(SAMPLE_DIR / f"demo_{name}.csv") for name in SCHEMAS}
    data["transactions"]["transaction_date"] = pd.to_datetime(data["transactions"]["transaction_date"], errors="coerce")
    data["expenses"]["expense_date"] = pd.to_datetime(data["expenses"]["expense_date"], errors="coerce")
    return data


def initialize_state() -> None:
    init_db()
    ensure_sample_files()
    if "datasets" not in st.session_state:
        persisted = load_active_datasets()
        st.session_state.datasets = persisted
        st.session_state.custom_mode = bool(persisted)
        if not persisted:
            st.session_state.demo_data = load_demo_data()
    if "active_page" not in st.session_state:
        st.session_state.active_page = NAVIGATION[0]
    if "workspace_page" not in st.session_state:
        st.session_state.workspace_page = SIDEBAR_NAVIGATION[0]
    if st.session_state.active_page not in NAVIGATION:
        st.session_state.active_page = PUBLIC_NAVIGATION[0]
    if "filter_config" not in st.session_state:
        st.session_state.filter_config = {}


def get_dataset(dataset_type: str) -> pd.DataFrame | None:
    if st.session_state.custom_mode:
        item = st.session_state.datasets.get(dataset_type)
        return item.get("clean") if item else None
    return st.session_state.demo_data.get(dataset_type)


def get_transactions() -> pd.DataFrame:
    value = get_dataset("transactions")
    return value.copy() if value is not None else pd.DataFrame()


def render_header(title: str, description: str, demo: bool = False) -> None:
    left, right = st.columns([0.78, 0.22])
    with left:
        st.markdown(f"<div class='bp-eyebrow'>BIZPULSE AI · BUSINESS INTELLIGENCE</div><h1>{title}</h1><div class='bp-muted'>{description}</div>", unsafe_allow_html=True)
    with right:
        if demo:
            st.markdown(f"<div style='text-align:right;padding-top:15px'><span class='bp-pill'>{SYNTHETIC_LABEL}</span></div>", unsafe_allow_html=True)
        elif st.session_state.custom_mode:
            st.markdown("<div style='text-align:right;padding-top:15px'><span class='bp-pill'>UPLOADED DATA</span></div>", unsafe_allow_html=True)
    st.write("")


def chart_layout(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=15, r=15, t=25, b=15),
                      font=dict(family="DM Sans, sans-serif", color=PALETTE["navy"]),
                      paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def apply_filters(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if frame.empty or "transaction_date" not in frame:
        st.warning("Load a transaction dataset with a mapped transaction date to use dashboard filters.")
        return frame.copy(), {}
    dates = pd.to_datetime(frame.transaction_date, errors="coerce").dropna()
    if dates.empty:
        st.warning("No valid transaction dates are available for filtering.")
        return frame.copy(), {}
    start_default, end_default = dates.min().date(), dates.max().date()
    with st.container(border=True):
        st.markdown("**Analysis filters**")
        configs = list_configs()
        if configs:
            saved_labels = ["Choose saved filters…", *[f"{item['name']} · {item['created_at'][:10]}" for item in configs]]
            sc1, sc2 = st.columns([.7, .3])
            saved_choice = sc1.selectbox("Saved configuration", saved_labels, key="saved_filter_choice")
            if sc2.button("Load saved filters", key="load_saved_filters") and saved_choice != saved_labels[0]:
                chosen_config = configs[saved_labels.index(saved_choice) - 1]["config"]
                start_value = pd.Timestamp(chosen_config["start"]).date()
                end_value = pd.Timestamp(chosen_config["end"]).date()
                st.session_state["date_filter"] = (start_value, end_value)
                st.session_state["branch_filter"] = chosen_config.get("branches", [])
                st.session_state["category_filter"] = chosen_config.get("categories", [])
                st.session_state["product_filter"] = chosen_config.get("products", [])
                st.rerun()
        c1, c2, c3, c4 = st.columns([1.15, 1, 1, 1])
        with c1:
            date_range = st.date_input("Date range", value=(start_default, end_default), min_value=start_default, max_value=end_default, key="date_filter")
        branches = sorted(frame.branch.dropna().astype(str).unique()) if "branch" in frame else []
        categories = sorted(frame.category.dropna().astype(str).unique()) if "category" in frame else []
        products = sorted(frame.product_name.dropna().astype(str).unique()) if "product_name" in frame else []
        with c2:
            branch_sel = st.multiselect("Branch", branches, placeholder="All branches", key="branch_filter") if branches else []
        with c3:
            category_sel = st.multiselect("Category", categories, placeholder="All categories", key="category_filter") if categories else []
        with c4:
            product_sel = st.multiselect("Product", products, placeholder="All products", key="product_filter") if products else []
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start, end = date_range
    else:
        start, end = start_default, end_default
    filtered = filter_transactions(frame, start, end, branch_sel, category_sel, product_sel)
    flagged_invalid = int(filtered["_invalid_reason"].fillna("").ne("").sum()) if "_invalid_reason" in filtered else 0
    flagged_duplicates = int(filtered["_duplicate_record"].fillna(False).astype(bool).sum()) if "_duplicate_record" in filtered else 0
    if flagged_invalid or flagged_duplicates:
        st.warning(f"{flagged_invalid:,} invalid and {flagged_duplicates:,} duplicate rows match these filters. They are retained in the clean file and excluded from KPI/trend analysis. Review Data Management.")
    config = {"start": str(start), "end": str(end), "branches": branch_sel, "categories": category_sel, "products": product_sel}
    st.session_state.filter_config = config
    return filtered, config


def filter_expenses(frame: pd.DataFrame | None, config: dict[str, Any]) -> pd.DataFrame | None:
    if frame is None:
        return None
    df = frame.copy()
    if "_invalid_reason" in df:
        df = df[df["_invalid_reason"].fillna("").eq("")]
    if "_duplicate_record" in df:
        df = df[~df["_duplicate_record"].fillna(False).astype(bool)]
    if "amount" in df:
        df = df[pd.to_numeric(df.amount, errors="coerce").notna()]
    if "expense_date" in df and config:
        dates = pd.to_datetime(df.expense_date, errors="coerce")
        if config.get("start"):
            df = df.loc[dates >= pd.Timestamp(config["start"])]
            dates = pd.to_datetime(df.expense_date, errors="coerce")
        if config.get("end"):
            df = df.loc[dates < pd.Timestamp(config["end"]) + pd.Timedelta(days=1)]
    if config.get("branches") and "branch" in df:
        df = df[df.branch.astype(str).isin(config["branches"])]
    return df


def render_kpis(kpis: dict[str, Any]) -> None:
    metrics = [
        ("Revenue", money(kpis.get("revenue")), pct(kpis.get("revenue_growth_pct"))),
        ("Gross profit", money(kpis.get("gross_profit")), pct(kpis.get("profit_growth_pct"))),
        ("Gross margin", pct(kpis.get("gross_margin_pct")), None),
        ("Operating profit", money(kpis.get("operating_profit")), None),
        ("Expenses", money(kpis.get("expenses")), None),
        ("Transactions", money(kpis.get("transactions")), None),
        ("Units sold", money(kpis.get("units"), 0), None),
        ("Average order value", money(kpis.get("average_order_value"), 2), None),
        ("Active customers", money(kpis.get("active_customers")), None),
    ]
    for row_start in range(0, len(metrics), 4):
        cols = st.columns(4)
        for col, (label, value, delta) in zip(cols, metrics[row_start:row_start + 4]):
            with col:
                st.metric(label, value, delta=delta if delta not in (None, "—") else None,
                          help="Unavailable means the selected dataset does not contain the fields required to calculate this metric.")


def render_insight_cards(insights: list[dict[str, str]]) -> None:
    if not insights:
        st.info("No prioritized rule-based insights were triggered for the current selection.")
        return
    for item in insights:
        color = "#B91C1C" if item.get("priority") == "High" else "#B45309" if item.get("priority") == "Medium" else "#0F766E"
        finding, priority, evidence, impact, action = (html.escape(str(item.get(k, ""))) for k in ("finding", "priority", "evidence", "impact", "action"))
        st.markdown(f"""<div class='bp-card'><div style='display:flex;justify-content:space-between;gap:12px'><div class='bp-card-title'>{finding}</div><span style='font-size:.72rem;font-weight:700;color:{color}'>{priority}</span></div><div class='bp-small'><b>Evidence:</b> {evidence}</div><div class='bp-small' style='margin-top:6px'><b>Impact:</b> {impact}</div><div class='bp-small' style='margin-top:6px'><b>Suggested action:</b> {action}</div></div>""", unsafe_allow_html=True)


def require_transactions(transactions: pd.DataFrame) -> bool:
    if transactions.empty:
        st.warning("No transaction dataset is active. Upload a transaction file in Data Management or restore the synthetic demonstration data.")
        return False
    return True


def render_local_illustration(filename: str, alt: str, css_class: str = "bp-illustration") -> None:
    """Render a bundled illustration without relying on remote image hosting."""
    image_path = ASSET_DIR / filename
    try:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    except OSError:
        st.info(alt)
        return
    safe_alt = html.escape(alt, quote=True)
    st.markdown(
        f"<img class='{html.escape(css_class, quote=True)}' src='data:image/svg+xml;base64,{encoded}' alt='{safe_alt}'>",
        unsafe_allow_html=True,
    )


def navigate_to(page: str) -> None:
    st.session_state.pending_navigation = page
    st.rerun()


def perform_global_search(query: str, transactions: pd.DataFrame) -> None:
    term = query.strip()
    if not term:
        st.session_state.global_search_result = {"query": "", "matches": pd.DataFrame(), "count": 0}
        return
    target = PAGE_SEARCH_ALIASES.get(term.casefold())
    if target is None:
        target = next((page for page in NAVIGATION if page.casefold() == term.casefold()), None)
    if target:
        st.session_state.global_search_result = None
        st.session_state.pending_navigation = target
        st.rerun()

    searchable_frames: list[tuple[str, pd.DataFrame | None]] = [
        ("Transactions", transactions),
        ("Customers", get_dataset("customers")),
        ("Products", get_dataset("products")),
        ("Branches", get_dataset("branches")),
        ("Operating expenses", get_dataset("expenses")),
    ]
    terms = [part for part in term.split() if part]
    matched_frames: list[pd.DataFrame] = []
    total_matches = 0
    for dataset_name, frame in searchable_frames:
        if frame is None or frame.empty:
            continue
        searchable = frame.fillna("").astype("string")
        mask = pd.Series(True, index=frame.index)
        for part in terms:
            in_any_column = searchable.apply(
                lambda column: column.str.contains(part, case=False, regex=False, na=False)
            ).any(axis=1)
            mask &= in_any_column
        hits = frame.loc[mask]
        total_matches += len(hits)
        if not hits.empty:
            view = hits.head(max(0, 100 - sum(len(item) for item in matched_frames))).copy()
            view.insert(0, "Dataset", dataset_name)
            matched_frames.append(view)
        if sum(len(item) for item in matched_frames) >= 100:
            break
    matches = pd.concat(matched_frames, ignore_index=True) if matched_frames else pd.DataFrame()
    st.session_state.global_search_result = {"query": term, "matches": matches, "count": total_matches}


def render_global_search_results() -> None:
    result = st.session_state.get("global_search_result")
    if result is None:
        return
    query = html.escape(str(result.get("query", "")))
    heading_col, clear_col = st.columns([5, 1])
    with heading_col:
        st.markdown(f"#### Search results{f' for “{query}”' if query else ''}")
    if clear_col.button("Clear", key="clear_global_search", width="stretch"):
        st.session_state.global_search_result = None
        st.rerun()
    matches = result.get("matches", pd.DataFrame())
    if not query:
        st.info("Enter a page name, product, customer, branch or transaction value to search.")
    elif matches.empty:
        st.info("No matching records found in the active datasets.")
    else:
        st.caption(f"Found {result['count']:,} matching records. Showing up to 100 rows across active datasets.")
        st.dataframe(matches, width="stretch", hide_index=True)
    st.markdown("<hr class='bp-divider'>", unsafe_allow_html=True)


def render_top_navigation(transactions: pd.DataFrame) -> None:
    if st.session_state.get("responsive_navigation") != st.session_state.active_page:
        st.session_state.responsive_navigation = st.session_state.active_page
    st.selectbox("Workspace", NAVIGATION, key="responsive_navigation",
                 label_visibility="collapsed", on_change=sync_responsive_page)
    st.markdown("<div class='bp-topnav-caption'>BizPulse AI</div>", unsafe_allow_html=True)
    nav_cols = st.columns([2.1, 1.1, 1.25, 1.2, 2.1], gap="small")
    nav_keys = [("Home", "topnav_home"), ("About Us", "topnav_about"), ("Contact Us", "topnav_contact")]
    for column, (label, key) in zip(nav_cols[1:4], nav_keys):
        if column.button(label, key=key, width="stretch",
                         type="primary" if st.session_state.active_page == label else "secondary"):
            st.session_state.active_page = label
            st.session_state.global_search_result = None
            st.session_state.global_search_input = ""
            st.rerun()

    with st.form("global_search_form", clear_on_submit=False):
        search_col, button_col = st.columns([6.4, 1.0], gap="small")
        query = search_col.text_input(
            "Search BizPulse", placeholder="Search pages, products, customers, branches or transactions...",
            label_visibility="collapsed", key="global_search_input",
        )
        search_submitted = button_col.form_submit_button("Search", type="primary", width="stretch")
    if search_submitted:
        perform_global_search(query, transactions)
    render_global_search_results()


def page_home(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    left, right = st.columns([1.05, .95], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            "<div class='bp-hero'><div class='bp-eyebrow'>BUSINESS PERFORMANCE, MADE CLEAR</div>"
            "<h1>Turn your data into your next smart move.</h1>"
            "<p>Bring your sales spreadsheet. BizPulse AI organizes the numbers, surfaces the patterns, and helps you decide what to do next.</p></div>",
            unsafe_allow_html=True,
        )
        st.write("")
        action_a, action_b = st.columns(2)
        if action_a.button("Explore the dashboard", type="primary", width="stretch", key="home_dashboard"):
            navigate_to("Executive Overview")
        if action_b.button("Upload my data", width="stretch", key="home_upload"):
            navigate_to("Data Management")
        if demo:
            st.caption("The current workspace uses synthetic demonstration records. Upload your own file to analyze your business.")
        elif not transactions.empty:
            st.caption("Your uploaded business dataset is active in this workspace.")
    slides = [
        ("PERFORMANCE", "Spot the signals", "Follow sales and profitability patterns from the records you upload.", "bizpulse_hero.svg", "Illustration of a business analytics dashboard"),
        ("CUSTOMER INTELLIGENCE", "Understand your customers", "Compare observed customer and product patterns with clear supporting evidence.", "bizpulse_about.svg", "Illustration of business analytics and customer information"),
        ("DECISION SUPPORT", "Move from insight to action", "Explore the analysis, then choose a practical next step with confidence.", "bizpulse_contact.svg", "Illustration representing business communication and action"),
    ]
    slide_index = int(st.session_state.get("home_carousel_index", 0)) % len(slides)
    slide = slides[slide_index]
    with right, st.container(border=True, key="home_carousel"):
        st.markdown(f"<div class='bp-carousel-kicker'>{slide[0]} · {slide_index + 1:02d} / {len(slides):02d}</div><div class='bp-carousel-title'>{slide[1]}</div><div class='bp-carousel-copy'>{slide[2]}</div>", unsafe_allow_html=True)
        render_local_illustration(slide[3], slide[4], "bp-illustration bp-carousel-visual")
        previous_col, indicator_col, next_col = st.columns([1, 1.2, 1], gap="small")
        if previous_col.button("Previous", key="carousel_previous", width="stretch"):
            st.session_state.home_carousel_index = (slide_index - 1) % len(slides)
            st.rerun()
        indicator_col.markdown(f"<div class='bp-illustration-note' style='padding-top:8px'>Slide {slide_index + 1} of {len(slides)}</div>", unsafe_allow_html=True)
        if next_col.button("Next", key="carousel_next", width="stretch"):
            st.session_state.home_carousel_index = (slide_index + 1) % len(slides)
            st.rerun()

    st.write("")
    st.markdown("<div class='bp-eyebrow'>YOUR BUSINESS, IN FOCUS</div><h2>Clear answers start with the data you already have</h2>", unsafe_allow_html=True)
    if not transactions.empty:
        safe_transactions = valid_transactions(transactions)
        kpis = transaction_kpis(safe_transactions, expenses)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Revenue in active data", money(kpis.get("revenue")))
        k2.metric("Gross profit", money(kpis.get("gross_profit")))
        k3.metric("Transactions", f"{kpis.get('transactions', 0):,}")
        k4.metric("Active customers", f"{kpis.get('active_customers'):,}" if kpis.get("active_customers") is not None else "Unavailable")
        st.caption("These figures summarize the active transaction dataset. The detailed dashboard includes date, branch, category and product filters.")
    else:
        st.info("No sales sheet is active yet. Add a CSV or Excel file in Data Management to begin. BizPulse will preview the columns and suggest matches before analysis.")

    feature_columns = st.columns(3)
    features = [
        ("01", "Understand performance", "Track revenue, gross profit, customer activity and branch results from the rows you upload."),
        ("02", "Find useful patterns", "Compare products, review customer segments and check unusual records that may need attention."),
        ("03", "Plan with evidence", "Evaluate forecasts against a simple baseline and ask the local business advisor about your data."),
    ]
    for column, (number, title, description) in zip(feature_columns, features):
        with column:
            st.markdown(f"<div class='bp-feature'><div class='bp-eyebrow'>{number} / BIZPULSE</div><h3>{title}</h3><div class='bp-muted'>{description}</div></div>", unsafe_allow_html=True)

    st.write("")
    st.subheader("From spreadsheet to decision")
    step_columns = st.columns(3)
    steps = [("1", "Add a file", "Upload a sales or order sheet in CSV or Excel format."),
             ("2", "Review the matches", "Check BizPulse's suggested columns and data quality notes."),
             ("3", "Explore the results", "Use the dashboards and analytical tools to investigate the evidence.")]
    for column, (number, title, description) in zip(step_columns, steps):
        with column:
            st.markdown(f"<div class='bp-step'><div class='bp-step-number'>{number}</div><h3>{title}</h3><div class='bp-muted'>{description}</div></div>", unsafe_allow_html=True)


def page_about(demo: bool) -> None:
    render_header("About BizPulse AI", "A practical decision-support workspace for small and growing businesses.", demo)
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown("### Make business data easier to act on")
        st.markdown("BizPulse AI brings routine business analysis into one place. Upload a spreadsheet, review what the data contains, and move from performance summaries to focused questions about sales, costs, products, customers and branches.")
        st.markdown("The platform is designed for owners, managers and business students who need results they can explain. Each metric is calculated from the active dataset, and unavailable information is identified instead of being filled with made-up values.")
    with right:
        render_local_illustration("bizpulse_about.svg", "Illustration of connected business information and analysis")
    st.write("")
    st.subheader("Built around transparent analysis")
    cols = st.columns(3)
    principles = [
        ("Traceable numbers", "KPIs and charts use the uploaded or labeled demonstration data, with financial calculations kept distinct."),
        ("Useful methods", "Forecast validation is time-based; anomaly review uses Isolation Forest; customer tools include RFM and scaled K-Means."),
        ("Clear limits", "Results depend on the fields and history available. Flags and forecasts guide review; they do not establish cause or certainty."),
    ]
    for column, (title, description) in zip(cols, principles):
        with column:
            st.markdown(f"<div class='bp-feature'><h3>{title}</h3><div class='bp-muted'>{description}</div></div>", unsafe_allow_html=True)
    st.caption("The bundled business records are fictional demonstration data. Uploaded files are kept in this local application's data folder and can be removed using the reset option in Data Management.")


def page_contact() -> None:
    render_header("Contact Us", "Share feedback or tell us what would make business analysis easier for you.", False)
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        render_local_illustration("bizpulse_contact.svg", "Illustration of a message being shared with the BizPulse team")
        st.markdown("<div class='bp-illustration-note'>Contact page artwork</div>", unsafe_allow_html=True)
    with right:
        st.subheader("Send a message")
        with st.form("contact_form", clear_on_submit=True):
            name = st.text_input("Your name", max_chars=100)
            email = st.text_input("Email address", max_chars=254)
            topic = st.selectbox("What is this about?", ["Product feedback", "Data import help", "Partnership", "Other"])
            message = st.text_area("Message", max_chars=3000, height=145)
            submitted = st.form_submit_button("Submit message", type="primary", width="stretch")
        if submitted:
            if not name.strip() or not email.strip() or not message.strip():
                st.error("Please add your name, email address and message before submitting.")
            elif not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email.strip()):
                st.error("Enter a valid email address so your message has a reply address.")
            else:
                save_contact_request(name, email, topic, message)
                st.session_state.contact_notice = "Your message was saved in this local demonstration workspace."
                st.rerun()
    if st.session_state.pop("contact_notice", None):
        st.success("Your message was saved in this local demonstration workspace.")
    st.info("This demo form stores messages in the local BizPulse database. It does not send email or notify a support team.")


def page_overview(transactions: pd.DataFrame, full: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Executive Overview", "A live view of sales performance, profitability and operational signals.", demo)
    if not require_transactions(transactions): return
    filtered, config = apply_filters(transactions)
    filtered = valid_transactions(filtered)
    exp = filter_expenses(expenses, config)
    kpis = transaction_kpis(filtered, exp)
    render_kpis(kpis)
    st.write("")
    left, right = st.columns([1.45, 1])
    with left:
        st.subheader("Revenue & gross profit trend")
        series = aggregate_sales(filtered, "Month", "revenue")
        fig = go.Figure()
        if not series.empty: fig.add_trace(go.Scatter(x=series.period, y=series.revenue, mode="lines+markers", name="Revenue", line=dict(color=PALETTE["teal"], width=3), fill="tozeroy", fillcolor="rgba(20,184,166,.08)"))
        if "profit" in filtered:
            profit_series = aggregate_sales(filtered, "Month", "profit")
            fig.add_trace(go.Scatter(x=profit_series.period, y=profit_series.profit, mode="lines+markers", name="Gross profit", line=dict(color=PALETTE["navy"], width=2.5)))
        fig.update_layout(hovermode="x unified", yaxis_title="Amount", xaxis_title="")
        st.plotly_chart(chart_layout(fig, 350), width="stretch", key="overview_trend")
    with right:
        st.subheader("Sales by category")
        if "category" in filtered and "revenue" in filtered:
            cat = filtered.groupby("category", as_index=False).revenue.sum().sort_values("revenue")
            fig = px.bar(cat, x="revenue", y="category", orientation="h", color="revenue", color_continuous_scale=["#BFECE5", PALETTE["teal"]], labels={"revenue": "Revenue", "category": ""})
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_layout(fig, 350), width="stretch", key="overview_category")
        else: st.info("Category analysis requires a mapped category and revenue.")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Branch performance")
        branch = branch_performance(filtered)
        if not branch.empty:
            fig = px.bar(branch.sort_values("revenue"), x="revenue", y="branch", orientation="h", color="revenue", color_continuous_scale=["#D7E7F1", PALETTE["blue"]], labels={"revenue": "Revenue", "branch": ""})
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_layout(fig, 300), width="stretch", key="overview_branch")
        else: st.info("Branch analysis requires a mapped branch field.")
    with right:
        st.subheader("Top products by revenue")
        products = product_performance(filtered)
        if not products.empty:
            cols = [c for c in ("product_name", "category", "revenue", "gross_profit", "units") if c in products]
            st.dataframe(products[cols].head(7), width="stretch", hide_index=True, column_config={"revenue": st.column_config.NumberColumn(format="$%.2f"), "gross_profit": st.column_config.NumberColumn(format="$%.2f")})
        else: st.info("Product analysis requires mapped product IDs and sales values.")
    st.subheader("Business alerts")
    render_insight_cards(automated_insights(filtered, exp))
    st.caption("Growth compares the available time span with the preceding equal span only when both periods exist in the active data. Expenses and net profit appear only when expense data is supplied.")


def page_sales(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Sales Analytics", "Explore sales cadence, growth, discounts and contribution by product, category and location.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    df = valid_transactions(df)
    if df.empty: st.info("No records match the current filters."); return
    count = int(df.transaction_id.nunique()) if "transaction_id" in df else len(df)
    revenue_total = float(df.revenue.sum()) if "revenue" in df else None
    order_value = revenue_total / count if revenue_total is not None and count else None
    units_total = float(df.quantity.sum()) if "quantity" in df else None
    avg_discount = float(df.discount.mean()) if "discount" in df and df.discount.notna().any() else None
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Transactions", money(count))
    kpi_cols[1].metric("Average order value", money(order_value, 2))
    kpi_cols[2].metric("Units sold", money(units_total, 0))
    kpi_cols[3].metric("Average discount / line", money(avg_discount, 2))
    c1, c2 = st.columns([1, 2])
    with c1:
        grain = st.selectbox("Sales period", ["Day", "Week", "Month", "Quarter"], index=2, key="sales_grain")
    with c2:
        metric = st.selectbox("Measure", ["revenue", "profit", "quantity"], format_func=lambda x: {"revenue": "Revenue", "profit": "Gross profit", "quantity": "Units sold"}[x], key="sales_metric")
    if metric not in df:
        st.info(f"{metric.title()} is unavailable because the required field is missing.")
    else:
        trend = aggregate_sales(df, grain, metric)
        fig = px.area(trend, x="period", y=metric, color_discrete_sequence=[PALETTE["teal"]], labels={"period": "", metric: metric.title()})
        st.plotly_chart(chart_layout(fig, 360), width="stretch", key="sales_period_chart")
        if grain == "Month" and metric == "revenue":
            growth = monthly_growth(df)
            st.subheader("Month-over-month change")
            fig = px.bar(growth.dropna(subset=["growth_pct"]), x="month", y="growth_pct", color="growth_pct", color_continuous_scale=[PALETTE["red"], "#CBD5E1", PALETTE["teal"]], labels={"growth_pct": "Change (%)", "month": ""})
            st.plotly_chart(chart_layout(fig, 270), width="stretch", key="sales_growth")
    if {"transaction_date", "revenue"}.issubset(df.columns):
        st.subheader("Year-over-year sales pattern")
        yoy = df.assign(year=pd.to_datetime(df.transaction_date).dt.year,
                        month_number=pd.to_datetime(df.transaction_date).dt.month,
                        month_name=pd.to_datetime(df.transaction_date).dt.strftime("%b")).groupby(["year", "month_number", "month_name"], as_index=False).revenue.sum()
        if yoy.year.nunique() >= 2:
            month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            fig = px.line(yoy, x="month_name", y="revenue", color="year", markers=True,
                          category_orders={"month_name": month_order}, labels={"month_name": "", "revenue": "Revenue", "year": "Year"})
            st.plotly_chart(chart_layout(fig, 320), width="stretch", key="sales_yoy")
        else:
            st.caption("Year-over-year comparison needs records from at least two calendar years in the selected date range.")
        daily = aggregate_sales(df, "Day", "revenue")
        if not daily.empty:
            peak = daily.loc[daily.revenue.idxmax()]
            st.metric("Peak observed sales day", pd.Timestamp(peak.period).strftime("%d %b %Y"), help=f"Revenue on peak day: {money(peak.revenue, 2)}")
        if "category" in df:
            monthly = df.assign(month=pd.to_datetime(df.transaction_date).dt.to_period("M").dt.to_timestamp()).groupby(["month", "category"], as_index=False).revenue.sum()
            months = sorted(monthly.month.unique())
            if len(months) >= 2:
                recent = monthly[monthly.month == months[-1]].set_index("category").revenue
                previous = monthly[monthly.month == months[-2]].set_index("category").revenue
                category_change = pd.DataFrame({"previous_month_revenue": previous, "latest_month_revenue": recent}).fillna(0)
                category_change["change_pct"] = np.where(category_change.previous_month_revenue.ne(0),
                                                         (category_change.latest_month_revenue / category_change.previous_month_revenue - 1) * 100, np.nan)
                st.subheader("Fastest-growing and declining categories")
                st.caption(f"Observed change: {pd.Timestamp(months[-2]):%b %Y} to {pd.Timestamp(months[-1]):%b %Y}; the latest month may be incomplete.")
                st.dataframe(category_change.sort_values("change_pct", ascending=False).reset_index(), width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    for col, dimension in zip((a, b, c), ("category", "branch", "region")):
        with col:
            st.subheader(f"Revenue by {dimension}")
            if dimension in df and "revenue" in df:
                aggregate = df.groupby(dimension, as_index=False).revenue.sum().sort_values("revenue", ascending=False)
                st.dataframe(aggregate, width="stretch", hide_index=True)
            else: st.caption(f"Map {dimension} to analyze this view.")
    st.subheader("Product sales and discounts")
    left, right = st.columns(2)
    with left:
        products = product_performance(df)
        if not products.empty and "revenue" in products:
            st.dataframe(products.head(30), width="stretch", hide_index=True)
    with right:
        if "discount" in df and "revenue" in df:
            d = df.assign(discount_rate=np.where(df.quantity.fillna(0).ne(0) & df.unit_price.fillna(0).ne(0), df.discount / (df.quantity * df.unit_price) * 100, np.nan)) if {"quantity", "unit_price"}.issubset(df.columns) else df.copy()
            if "discount_rate" in d:
                fig = px.scatter(d, x="discount_rate", y="revenue", color="category" if "category" in d else None, opacity=.55, labels={"discount_rate": "Discount (% of gross sales)", "revenue": "Revenue"})
                st.plotly_chart(chart_layout(fig, 330), width="stretch", key="discount_scatter")
            st.metric("Average recorded discount", money(df.discount.mean(), 2))
        else: st.info("Discount analysis is unavailable without a mapped discount field.")


def page_financial(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Financial Analysis", "Separate gross profitability from operating expenses and net results.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    df = valid_transactions(df)
    exp = filter_expenses(expenses, config)
    kpis = transaction_kpis(df, exp)
    cols = st.columns(5)
    for col, title, value in zip(cols, ["Revenue", "Cost of goods sold", "Gross profit", "Gross margin", "Operating expenses"],
                                 [money(kpis["revenue"]), money(kpis["cost"]), money(kpis["gross_profit"]), pct(kpis["gross_margin_pct"]), money(kpis["expenses"])]) :
        col.metric(title, value)
    if kpis["operating_profit"] is not None:
        st.success(f"Operating profit after the supplied expense records: {money(kpis['operating_profit'])}. Net profit remains unavailable because completeness of all required expense categories, interest and tax cannot be established.")
    elif exp is None or exp.empty:
        st.info("Operating expenses are not available for this selection. Operating profit and net profit are therefore unavailable.")
    st.subheader("Revenue, cost and gross profit")
    if "transaction_date" in df and "revenue" in df:
        rev = aggregate_sales(df, "Month", "revenue").rename(columns={"revenue": "Revenue"})
        fig = go.Figure()
        fig.add_trace(go.Bar(x=rev.period, y=rev.Revenue, name="Revenue", marker_color=PALETTE["teal"]))
        if "cost" in df:
            cost = aggregate_sales(df, "Month", "cost")
            fig.add_trace(go.Bar(x=cost.period, y=cost.cost, name="Cost of goods sold", marker_color="#94A3B8"))
        if "profit" in df:
            profit = aggregate_sales(df, "Month", "profit")
            fig.add_trace(go.Scatter(x=profit.period, y=profit.profit, name="Gross profit", mode="lines+markers", line=dict(color=PALETTE["navy"], width=3)))
        fig.update_layout(barmode="group", yaxis_title="Amount", xaxis_title="")
        st.plotly_chart(chart_layout(fig, 350), width="stretch", key="financial_trend")
    left, right = st.columns(2)
    with left:
        st.subheader("Product profitability")
        products = product_performance(df)
        if "gross_profit" in products:
            st.dataframe(products.sort_values("gross_profit", ascending=False).head(20), width="stretch", hide_index=True)
        else: st.info("Unit cost or gross profit is not mapped, so product profitability is unavailable.")
    with right:
        st.subheader("Operating expense composition")
        if exp is not None and not exp.empty and "expense_category" in exp and "amount" in exp:
            composition = exp.groupby("expense_category", as_index=False).amount.sum()
            fig = px.pie(composition, names="expense_category", values="amount", hole=.55, color_discrete_sequence=[PALETTE["teal"], PALETTE["navy"], PALETTE["blue"], PALETTE["gold"], "#A78BFA"])
            st.plotly_chart(chart_layout(fig, 330), width="stretch", key="expense_composition")
        else: st.info("Upload an operating expenses dataset with date, category and amount to enable this analysis.")
    if "profit" in df:
        low = product_performance(df).dropna(subset=["margin_pct"]).nsmallest(5, "margin_pct")
        if not low.empty:
            st.subheader("Low-margin products to review")
            st.dataframe(low[[c for c in ("product_name", "category", "revenue", "gross_profit", "margin_pct") if c in low]], width="stretch", hide_index=True)
    st.caption("Costs and discounts are not subtracted twice. Existing revenue values are retained; revenue is derived only if absent and quantity, unit price and discount are available.")


def page_products(transactions: pd.DataFrame, demo: bool) -> None:
    render_header("Product Intelligence", "Find portfolio concentration, margin leaders and products that merit a closer look.", demo)
    if not require_transactions(transactions): return
    df, _ = apply_filters(transactions)
    products = product_performance(df)
    if products.empty:
        st.info("Product intelligence needs product IDs and at least one sales value."); return
    a, b, c = st.columns(3)
    a.metric("Products analyzed", f"{len(products):,}")
    b.metric("Highest revenue product", str(products.iloc[0].get("product_name", products.iloc[0].get("product_id"))))
    c.metric("Portfolio revenue", money(products.revenue.sum()))
    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Revenue by product")
        top = products.head(15).sort_values("revenue")
        name_col = "product_name" if "product_name" in top else "product_id"
        fig = px.bar(top, x="revenue", y=name_col, orientation="h", color="margin_pct" if "margin_pct" in top else "revenue", color_continuous_scale="Teal", labels={"revenue": "Revenue", name_col: "", "margin_pct": "Margin (%)"})
        st.plotly_chart(chart_layout(fig, 430), width="stretch", key="product_revenue")
    with right:
        st.subheader("Configurable ABC classification")
        c1, c2 = st.columns(2)
        a_cut = c1.slider("A cutoff (%)", 65, 90, 80, key="abc_a") / 100
        b_cut = c2.slider("A + B cutoff (%)", 90, 99, 95, key="abc_b") / 100
        if b_cut <= a_cut: b_cut = min(.99, a_cut + .05)
        abc = abc_classification(products, a_cut, b_cut)
        counts = abc.abc_class.value_counts().rename_axis("Class").reset_index(name="Products")
        fig = px.pie(counts, names="Class", values="Products", hole=.55, color="Class", color_discrete_map={"A": PALETTE["teal"], "B": PALETTE["blue"], "C": "#CBD5E1"})
        st.plotly_chart(chart_layout(fig, 240), width="stretch", key="abc_pie")
        st.caption(f"Sorted by revenue contribution; class A includes products up to roughly {a_cut:.0%}, B to {b_cut:.0%}, C the remainder. A boundary product can cross a cutoff because products are not split.")
    st.subheader("Product scorecard")
    st.dataframe(abc, width="stretch", hide_index=True)
    if "margin_pct" in products:
        median_margin = products.margin_pct.median()
        high_rev_low_margin = products[(products.revenue >= products.revenue.quantile(.75)) & (products.margin_pct < median_margin)]
        if not high_rev_low_margin.empty:
            st.warning("High-revenue, below-median-margin items: " + ", ".join(high_rev_low_margin.get("product_name", high_rev_low_margin.product_id).astype(str).head(6)))
        high_value = products[(products.revenue >= products.revenue.quantile(.75)) & (products.margin_pct >= median_margin)]
        if not high_value.empty:
            st.success("High-revenue, above-median-margin items to protect: " + ", ".join(high_value.get("product_name", high_value.product_id).astype(str).head(6)))
        low_performers = products[(products.revenue <= products.revenue.quantile(.25)) & (products.margin_pct <= median_margin)]
        if not low_performers.empty:
            st.info("Low-revenue, below-median-margin items to review: " + ", ".join(low_performers.get("product_name", low_performers.product_id).astype(str).head(6)))
    if "growth_pct" in products and products.growth_pct.notna().any():
        st.subheader("Product growth across the selected history")
        st.caption("Growth compares each product's later half of observed history with the earlier half; periods may have different trading-day patterns.")
        st.dataframe(products.sort_values("growth_pct", ascending=False)[[c for c in ("product_name", "product_id", "category", "growth_pct", "revenue") if c in products]], width="stretch", hide_index=True)


def page_customers(transactions: pd.DataFrame, demo: bool) -> None:
    render_header("Customer Intelligence", "Segment customers by observed recency, frequency and spend.", demo)
    if not require_transactions(transactions): return
    df, _ = apply_filters(transactions)
    rfm = rfm_analysis(df)
    if rfm.empty:
        st.info("Customer intelligence requires customer_id, transaction_date and revenue. Map missing fields in Data Management."); return
    counts = rfm.groupby("segment", as_index=False).agg(customers=("customer_id", "count"), revenue=("monetary", "sum"))
    counts["revenue_share_pct"] = counts.revenue / counts.revenue.sum() * 100 if counts.revenue.sum() else 0
    left, right = st.columns(2)
    with left:
        st.subheader("RFM customer segments")
        fig = px.bar(counts.sort_values("customers"), x="customers", y="segment", orientation="h", color="segment", labels={"customers": "Customers", "segment": ""})
        st.plotly_chart(chart_layout(fig, 340), width="stretch", key="rfm_distribution")
    with right:
        st.subheader("Revenue contribution")
        fig = px.pie(counts, names="segment", values="revenue", hole=.55, color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(chart_layout(fig, 340), width="stretch", key="rfm_revenue")
    st.dataframe(counts.sort_values("revenue", ascending=False), width="stretch", hide_index=True)
    with st.expander("RFM methodology"):
        st.write("Recency is days since the last purchase relative to one day after the latest observed transaction. Frequency counts unique transaction IDs where available. Monetary is the sum of observed revenue. Scores use quintile ranks; they are relative to the selected data and should not be read as absolute service tiers.")
    st.subheader("K-Means customer clustering")
    left, right = st.columns([.25, .75])
    clusters = left.slider("Number of clusters", min_value=2, max_value=min(8, max(2, len(rfm))), value=min(4, max(2, len(rfm))), key="kmeans_k")
    cluster_data, profile = customer_clusters(df, clusters)
    if not profile.empty:
        fig = px.scatter(profile, x="average_frequency", y="average_spend", size="customers", color="cluster", hover_data=["average_recency", "revenue_share_pct", "characteristic"], labels={"average_frequency": "Average purchases", "average_spend": "Average customer spend", "cluster": "Cluster"})
        right.plotly_chart(chart_layout(fig, 340), width="stretch", key="kmeans_profile")
        st.dataframe(profile, width="stretch", hide_index=True)
        st.caption("K-Means uses standardized log-scaled recency, frequency and monetary features. Cluster numbers are arbitrary; characteristics are calculated from cluster averages.")
    else: st.info("Not enough customer records to form clusters.")
    with st.expander("Customer-level RFM table"):
        st.dataframe(rfm, width="stretch", hide_index=True)


def page_branches(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Branch Performance", "Compare branch scale, margin, activity and growth using the filtered transaction records.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    df = valid_transactions(df)
    branches = branch_performance(df)
    if branches.empty:
        st.info("Branch performance needs a mapped branch field."); return
    metric_options = [c for c in ("revenue", "gross_profit", "transactions", "average_order_value", "growth_pct") if c in branches]
    metric = st.selectbox("Rank branches by", metric_options, format_func=lambda v: v.replace("_", " ").title(), key="branch_rank")
    ranked = branches.sort_values(metric, ascending=False, na_position="last")
    fig = px.bar(ranked, x=metric, y="branch", orientation="h", color=metric, color_continuous_scale=["#CFE9E4", PALETTE["teal"]], labels={metric: metric.replace("_", " ").title(), "branch": ""})
    st.plotly_chart(chart_layout(fig, 370), width="stretch", key="branch_rank_chart")
    st.subheader("Branch scorecard")
    exp = filter_expenses(expenses, config)
    if exp is not None and not exp.empty and "branch" in exp and "amount" in exp:
        exp_branch = exp.groupby("branch", as_index=False).amount.sum().rename(columns={"amount": "provided_operating_expenses"})
        ranked = ranked.merge(exp_branch, on="branch", how="left")
        if "gross_profit" in ranked:
            ranked["operating_profit_after_provided_expenses"] = ranked.gross_profit - ranked.provided_operating_expenses
        st.caption("Expense-adjusted figures subtract only the expense records supplied. They are not net profit.")
    st.dataframe(ranked, width="stretch", hide_index=True)
    if {"branch", "category", "revenue"}.issubset(df.columns):
        st.subheader("Branch product mix")
        mix = df.groupby(["branch", "category"], as_index=False).revenue.sum()
        fig = px.bar(mix, x="branch", y="revenue", color="category", barmode="stack", labels={"branch": "", "revenue": "Revenue", "category": "Category"})
        st.plotly_chart(chart_layout(fig, 350), width="stretch", key="branch_product_mix")
    if len(ranked) > 1:
        low = ranked.iloc[-1]
        st.info(f"{low.branch} ranks last by {metric.replace('_', ' ')} in this selection. Compare trading days, customer activity, product mix and margin before treating the rank as evidence of operational underperformance.")


def page_forecasting(transactions: pd.DataFrame, demo: bool) -> None:
    render_header("AI Forecasting", "Compare real forecasting models with a seasonal-naive baseline using a chronological holdout.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    col1, col2, col3 = st.columns([.3, .4, .3])
    horizon = col1.selectbox("Forecast horizon", [30, 60, 90], format_func=lambda n: f"Next {n} days", key="forecast_horizon")
    selected = col2.selectbox("Forecast model", ["Auto", "Seasonal naive baseline", "Exponential smoothing", "Random forest regression"], key="forecast_model")
    run = col3.button("Run forecast", type="primary", width="stretch", key="run_forecast")
    if run:
        with st.spinner("Backtesting candidate models and building the forecast…"):
            result = forecast_revenue(df, horizon, selected)
            st.session_state.forecast_result = result
            st.session_state.forecast_filter_config = config
            if result.get("available"):
                save_analysis_history("forecast", {"selected_model": result["selected_model"], "horizon_days": horizon,
                                                    "metrics": result["selected_metrics"], "forecast": result["forecast"].to_dict("records"),
                                                    "filters": config})
            else:
                save_analysis_history("forecast", {"available": False, "reason": result.get("reason"), "filters": config})
    result = st.session_state.get("forecast_result")
    if st.session_state.get("forecast_filter_config") != config:
        result = None
    if not result:
        st.info("Choose the horizon and model, then run the forecast. Historical rows are aggregated to daily revenue; missing dates are treated as zero sales.")
        return
    if not result["available"]:
        st.warning(result["reason"]); return
    a, b, c, d = st.columns(4)
    a.metric("Selected model", result["selected_model"])
    b.metric("Holdout MAE", money(result["selected_metrics"]["mae"], 2))
    c.metric("Holdout RMSE", money(result["selected_metrics"]["rmse"], 2))
    d.metric("Holdout MAPE", pct(result["selected_metrics"]["mape_pct"]))
    st.caption(f"Validated on the final {result['validation_days']} days. " + ("Selected model beat the baseline." if result["beats_baseline"] else "Selected model did not beat the baseline; use the forecast cautiously."))
    history = result["history"].rename("actual").rename_axis("date").reset_index()
    forecast = result["forecast"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.date, y=history.actual, name="Historical actual", line=dict(color=PALETTE["navy"], width=2)))
    fig.add_trace(go.Scatter(x=forecast.date, y=forecast.upper_95_approx, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=forecast.date, y=forecast.lower_95_approx, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(20,184,166,.16)", name="Approx. error band"))
    fig.add_trace(go.Scatter(x=forecast.date, y=forecast.predicted_revenue, name="Forecast", line=dict(color=PALETTE["teal"], width=3, dash="dash")))
    fig.update_layout(yaxis_title="Daily revenue", xaxis_title="", hovermode="x unified")
    st.plotly_chart(chart_layout(fig, 390), width="stretch", key="forecast_chart")
    st.subheader("Time-based model comparison")
    st.dataframe(result["metrics"], width="stretch", hide_index=True)
    st.caption(result["methodology"])
    st.download_button("Download forecast CSV", forecast.to_csv(index=False).encode(), "bizpulse_forecast.csv", "text/csv")


def page_anomalies(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Anomaly Detection", "Isolation Forest flags unusual patterns for review; a flag is not evidence of fraud or misconduct.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    exp = filter_expenses(expenses, config)
    c1, c2, c3 = st.columns([.42, .25, .33])
    mode = c1.selectbox("Analyze", ["Transactions", "Daily revenue", "Product sales", "Branch performance", "Operating expenses"], key="anomaly_mode")
    expected_share_pct = c2.slider("Expected unusual share", .5, 15.0, 2.0, .5,
                                   format="%.1f%%", key="anomaly_contamination_pct")
    contamination = expected_share_pct / 100
    if c3.button("Detect anomalies", type="primary", width="stretch", key="run_anomalies"):
        with st.spinner("Fitting Isolation Forest to the selected data…"):
            try:
                st.session_state.anomaly_result = detect_anomalies(df, exp, mode, contamination)
                st.session_state.anomaly_filter_config = {"filters": config, "mode": mode, "contamination": contamination}
                st.session_state.anomaly_error = None
                anomaly_frame = st.session_state.anomaly_result
                save_analysis_history("anomaly_detection", {"mode": mode, "assessed": len(anomaly_frame),
                                                             "flagged": int(anomaly_frame.is_anomaly.sum()) if not anomaly_frame.empty and "is_anomaly" in anomaly_frame else 0,
                                                             "filters": config})
            except (ValueError, TypeError, KeyError, FloatingPointError) as exc:
                st.session_state.anomaly_result = None
                st.session_state.anomaly_error = str(exc)
    st.caption("Isolation Forest ranks points by how easily they can be isolated from the selected feature distribution. Expected values are simple peer medians or rolling medians for context, not model-based causal explanations.")
    result = st.session_state.get("anomaly_result")
    if st.session_state.get("anomaly_error"):
        st.error(f"Anomaly detection could not run: {st.session_state.anomaly_error}")
        return
    if st.session_state.get("anomaly_filter_config") != {"filters": config, "mode": mode, "contamination": contamination}:
        result = None
    if result is None:
        st.info("Select an analysis level and run detection."); return
    if result.empty:
        minimum = "five branches" if mode == "Branch performance" else "10 usable records"
        st.warning(f"This selection needs at least {minimum} and sufficient numeric fields. Check the active filters and mapped columns, then try again."); return
    flags = result[result.is_anomaly]
    a, b, c = st.columns(3)
    a.metric("Rows assessed", f"{len(result):,}")
    b.metric("Rows flagged", f"{len(flags):,}")
    c.metric("Flagged share", pct(len(flags) / len(result) * 100))
    if flags.empty: st.success("No records were flagged at this contamination setting.")
    else:
        view_columns = [c for c in ("transaction_date", "expense_date", "date", "transaction_id", "metric", "branch", "product_name", "observed", "expected", "anomaly_score", "explanation") if c in flags]
        st.dataframe(flags[view_columns], width="stretch", hide_index=True)
        st.download_button("Download flagged rows", flags[view_columns].to_csv(index=False).encode(), "bizpulse_anomalies.csv", "text/csv")


def page_advisor(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("AI Business Advisor", "Ask a focused question. Local analysis always supplies the measured evidence; OpenAI is optional.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    exp = filter_expenses(expenses, config)
    suggestions = ["Why has revenue changed?", "Which products generate the highest profit?", "Which branch is underperforming?", "Which customers contribute most to revenue?", "What are the biggest financial risks?", "What should the business prioritize next month?"]
    selected_prompt = st.selectbox("Suggested questions", ["Choose a prompt…", *suggestions], key="advisor_suggestion")
    if selected_prompt != "Choose a prompt…" and st.session_state.get("advisor_prompt_applied") != selected_prompt:
        st.session_state["advisor_question"] = selected_prompt
        st.session_state["advisor_prompt_applied"] = selected_prompt
    question = st.text_input("Your question", value="", placeholder="Ask about revenue, profit, customers, branches or risk", key="advisor_question")
    api_available = bool(_configured_api_key())
    use_openai = st.checkbox("Enhance the wording with OpenAI", value=api_available, disabled=not api_available, help="The local calculations remain the source of all numbers.")
    if st.button("Ask BizPulse", type="primary", key="ask_advisor"):
        if not question.strip(): st.warning("Enter a question to continue.")
        else:
            with st.spinner("Analyzing the active data…"):
                st.session_state.advisor_result = answer_question(question, df, exp, enhanced=use_openai)
                st.session_state.advisor_request = {"question": question, "filters": config}
    result = st.session_state.get("advisor_result")
    if st.session_state.get("advisor_request") != {"question": question, "filters": config}:
        result = None
    if result:
        if result.get("notice"): st.info(result["notice"])
        st.markdown(f"**Mode:** {result['mode']}")
        local = result["local"]
        text_values = {key: html.escape(str(value)) for key, value in local.items()}
        st.markdown(f"<div class='bp-card'><div class='bp-card-title'>{text_values['finding']}</div><p><b>Evidence</b><br>{text_values['evidence']}</p><p><b>Business significance</b><br>{text_values['significance']}</p><p><b>Recommendation</b><br>{text_values['recommendation']}</p><div class='bp-small'><b>Data limitations:</b> {text_values['limitations']}</div></div>", unsafe_allow_html=True)
        if result.get("enhanced_text"):
            escaped_text = html.escape(result["enhanced_text"]).replace("\n", "<br>")
            st.markdown("#### OpenAI wording enhancement")
            st.markdown(f"<div class='bp-card'>{escaped_text}</div>", unsafe_allow_html=True)
    st.caption("The advisor does not execute database actions. It does not infer causation or invent customer names. OpenAI requests include summarized dataset facts and the local answer, not uploaded raw files.")


def page_reports(transactions: pd.DataFrame, expenses: pd.DataFrame | None, demo: bool) -> None:
    render_header("Reports & Exports", "Generate a filtered snapshot and keep a local record of report history.", demo)
    if not require_transactions(transactions): return
    df, config = apply_filters(transactions)
    exp = filter_expenses(expenses, config)
    kpis = transaction_kpis(df, exp)
    products = product_performance(df)
    branches = branch_performance(df)
    customers = rfm_analysis(df)
    insights = automated_insights(df, exp)
    limits = ["Net profit is only meaningful when all expense categories are supplied and defined.",
              "Forecasting and anomaly findings are analytical signals, not guarantees or proof of misconduct.",
              "Customer IDs are treated as anonymous identifiers; no names or preferences are inferred."]
    forecast_result = st.session_state.get("forecast_result")
    if st.session_state.get("forecast_filter_config") != config:
        forecast_result = None
    forecast_frame = forecast_result.get("forecast") if forecast_result and forecast_result.get("available") else pd.DataFrame()
    forecast_summary = None
    if forecast_result and forecast_result.get("available"):
        fm = forecast_result["selected_metrics"]
        forecast_summary = {"selected_model": forecast_result["selected_model"], "mae": money(fm.get("mae"), 2),
                            "rmse": money(fm.get("rmse"), 2), "mape": pct(fm.get("mape_pct")),
                            "baseline": "beat" if forecast_result.get("beats_baseline") else "not beaten"}
    anomaly_result = st.session_state.get("anomaly_result")
    saved_anomaly_config = st.session_state.get("anomaly_filter_config", {})
    if saved_anomaly_config.get("filters") != config:
        anomaly_result = None
    anomaly_flags = anomaly_result[anomaly_result.is_anomaly] if isinstance(anomaly_result, pd.DataFrame) and not anomaly_result.empty and "is_anomaly" in anomaly_result else pd.DataFrame()
    anomaly_view = anomaly_flags[[c for c in ("transaction_date", "expense_date", "date", "transaction_id", "metric", "branch", "product_name", "observed", "expected", "anomaly_score", "explanation") if c in anomaly_flags]] if not anomaly_flags.empty else pd.DataFrame()
    anomaly_summary = {"flagged": len(anomaly_flags), "assessed": len(anomaly_result)} if isinstance(anomaly_result, pd.DataFrame) and not anomaly_result.empty else None
    st.subheader("Report preview")
    render_kpis(kpis)
    st.write(f"Included transaction records: **{len(df):,}**")
    render_insight_cards(insights[:3])
    st.markdown("#### Download current selection")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV", csv_export(df), "bizpulse_filtered_transactions.csv", "text/csv", width="stretch")
    excel_bytes = excel_export(df, kpis, products, branches, insights, customers, forecast_frame, anomaly_view, limits)
    c2.download_button("Download Excel report", excel_bytes, "bizpulse_business_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    pdf_bytes = pdf_export("BizPulse AI Executive Report", kpis, insights, limits, customers,
                           forecast_summary, anomaly_summary, products, branches)
    c3.download_button("Download PDF report", pdf_bytes, "bizpulse_executive_report.pdf", "application/pdf", width="stretch")
    if st.button("Save report to history", type="primary", key="save_report"):
        save_report_history("BizPulse AI Executive Report", "pdf", config, kpis, pdf_bytes, ".pdf")
        st.success("PDF report and its filtered summary were saved to local storage and SQLite history.")
    st.subheader("Recent saved reports")
    history = list_report_history()
    if history:
        st.dataframe(pd.DataFrame(history)[["title", "format", "created_at", "filter_json"]], width="stretch", hide_index=True)
        with st.expander("Download a saved report"):
            for item in history[:5]:
                payload = read_saved_report(item["file_path"]) if item.get("file_path") else None
                if payload:
                    st.download_button(f"{item['title']} · {item['created_at'][:10]}", payload,
                                       f"bizpulse_saved_report_{item['id'][:8]}.pdf", "application/pdf", key=f"saved_report_{item['id']}")
    else: st.caption("No saved reports yet.")


def template_excel() -> bytes:
    templates = {
        "Transactions": ["transaction_id", "transaction_date", "customer_id", "product_id", "product_name", "category", "branch", "region", "quantity", "unit_price", "discount", "unit_cost", "revenue", "cost", "profit"],
        "Expenses": ["expense_id", "expense_date", "branch", "expense_category", "amount"],
        "Customers": ["customer_id", "region"],
        "Products": ["product_id", "product_name", "category", "unit_price", "unit_cost"],
        "Branches": ["branch", "region"],
    }
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for sheet, fields in templates.items(): pd.DataFrame(columns=fields).to_excel(writer, sheet_name=sheet, index=False)
    return out.getvalue()


def page_data_management(demo: bool) -> None:
    render_header("Data Management", "Upload a business spreadsheet and let BizPulse prepare it for analysis.", demo)
    for note in st.session_state.get("transaction_enrichment_notes", []):
        st.info(note)
    st.markdown("### Add your spreadsheet")
    st.caption("Upload the sales, orders or business sheet you already use. BizPulse detects familiar headers, suggests the best worksheet and prepares common columns automatically.")
    uploaded = st.file_uploader("Choose a CSV or Excel workbook", type=["csv", "xlsx", "xlsm"], key="business_upload")
    t1, t2 = st.columns(2)
    transaction_template = pd.DataFrame(columns=SCHEMAS["transactions"]).to_csv(index=False).encode()
    t1.download_button("Download CSV schema template", transaction_template, "bizpulse_transactions_template.csv", "text/csv")
    t2.download_button("Download Excel template workbook", template_excel(), "bizpulse_upload_templates.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if uploaded is None:
        st.info("Start with your sales or order spreadsheet. You do not need to rename its headers first; review the suggested matches after upload, then select Import and analyze this sheet.")
    if uploaded is not None:
        try:
            sheet_name: str | int = 0
            if Path(uploaded.name).suffix.lower() in {".xlsx", ".xlsm"}:
                sheets = excel_sheets(uploaded)
                suggested_sheet = suggest_excel_sheet(uploaded) or sheets[0]
                if len(sheets) > 1:
                    sheet_name = st.selectbox("Worksheet to analyze", sheets, index=sheets.index(suggested_sheet),
                                              key=f"sheet_{uploaded.name}", help="BizPulse preselects the sheet with the most recognizable business columns. You can change it.")
                else:
                    sheet_name = sheets[0]
            raw = read_dataset(uploaded, sheet_name=sheet_name)
            inference_context = str(sheet_name) if Path(uploaded.name).suffix.lower() in {".xlsx", ".xlsm"} else Path(uploaded.name).stem
            inferred_role = infer_dataset_type([str(column) for column in raw.columns], context=inference_context)
            role = st.selectbox("Detected data type", list(SCHEMAS), index=list(SCHEMAS).index(inferred_role),
                                format_func=lambda value: value.title(), key=f"upload_role_{uploaded.name}_{sheet_name}",
                                help="Change this only if BizPulse guessed the kind of sheet incorrectly.")
            suggestions = suggest_mappings([str(column) for column in raw.columns], role)
            matched = {field: source for field, source in suggestions.items() if source is not None}
            if role == "transactions":
                has_sales_measure = bool(suggestions.get("revenue")) or bool(suggestions.get("quantity") and suggestions.get("unit_price"))
            elif role == "expenses":
                has_sales_measure = bool(suggestions.get("amount"))
            else:
                primary_field = {"customers": "customer_id", "products": "product_id", "branches": "branch"}[role]
                has_sales_measure = bool(suggestions.get(primary_field))

            with st.container(border=True):
                st.markdown("### Review what we found")
                info1, info2, info3 = st.columns(3)
                info1.metric("Rows", f"{len(raw):,}")
                info2.metric("Columns recognized", f"{len(matched)} of {len(raw.columns)}")
                info3.metric("Sheet type", role.title())
                if matched:
                    display_fields = ("transaction_date", "revenue", "quantity", "unit_price", "product_name", "product_id", "customer_id", "branch", "category")
                    match_text = [f"{field.replace('_', ' ').title()} ← {matched[field]}" for field in display_fields if field in matched]
                    st.caption("Detected columns: " + " · ".join(match_text[:7]))
                if role == "transactions" and not suggestions.get("revenue") and suggestions.get("quantity") and suggestions.get("unit_price"):
                    st.info("Revenue will be calculated from quantity × unit price. We will disclose this in the quality report.")
                if role == "transactions" and not suggestions.get("transaction_date"):
                    st.warning("No date column was recognized. You can still import sales totals, but date filters, trends and forecasting need a transaction date.")
                if role == "transactions" and not has_sales_measure:
                    st.warning("We could not find a sales total, or both quantity and unit price. Open the column mapping below and match the sales fields to continue.")
                with st.expander("Preview uploaded rows", expanded=False):
                    st.caption(f"{uploaded.name} · original file is preserved separately when imported")
                    st.dataframe(raw.head(12), width="stretch", hide_index=True)

            quick_import = st.button("Import and analyze this sheet", type="primary", disabled=not has_sales_measure,
                                     key=f"quick_import_{uploaded.name}_{sheet_name}")
            manual_mapping: dict[str, str | None] = {}
            with st.expander("Review or change column matches", expanded=not has_sales_measure):
                st.caption("Automatic matches are ready to use. Change any field that was missed or matched incorrectly; optional fields can stay unmapped.")
                with st.form(f"map_form_{role}_{uploaded.name}_{sheet_name}"):
                    cols = st.columns(3)
                    for idx, field in enumerate(SCHEMAS[role]):
                        with cols[idx % 3]:
                            options = ["(not mapped)", *[str(column) for column in raw.columns]]
                            suggested = suggestions.get(field)
                            default_index = options.index(suggested) if suggested in options else 0
                            selected = st.selectbox(field.replace("_", " ").title(), options, index=default_index,
                                                    key=f"map_{role}_{field}_{uploaded.name}_{sheet_name}")
                            manual_mapping[field] = None if selected == "(not mapped)" else selected
                    manual_import = st.form_submit_button("Import with these mappings", type="primary")

            if quick_import or manual_import:
                active_mapping = suggestions if quick_import else manual_mapping
                cleaned, quality = normalize_dataset(raw, role, active_mapping)
                stored_mapping = dict(active_mapping)
                stored_mapping["__sheet_name__"] = sheet_name
                metadata = save_dataset(role, uploaded.name, uploaded.getvalue(), raw, cleaned, quality, stored_mapping)
                st.session_state.datasets[role] = {"raw": raw.copy(), "clean": cleaned, "quality": quality,
                                                   "mapping": stored_mapping, "filename": uploaded.name, "persisted": True, "id": metadata["id"]}
                st.session_state.custom_mode = True
                st.session_state.upload_notice = f"{role.title()} sheet imported. Its raw file is preserved, and the mapped data is ready to analyze below."
                if "transactions" in st.session_state.datasets:
                    st.session_state.pending_navigation = "Executive Overview"
                st.rerun()
        except Exception as exc:
            st.error(f"Could not prepare this file: {exc}")
    st.markdown("---")
    st.subheader("Active datasets")
    active = st.session_state.datasets if st.session_state.custom_mode else {name: {"clean": data, "raw": data, "quality": {"total_records": len(data), "completeness_pct": 100, "invalid_records": 0, "duplicate_records": 0, "warnings": []}, "filename": f"demo_{name}.csv"} for name, data in st.session_state.demo_data.items()}
    if st.session_state.custom_mode and "transactions" not in active:
        st.info("To see sales KPIs, trends and forecasts, add a sales or order sheet. Customer, product, branch and expense sheets can be added afterward to enrich the analysis.")
    if not active:
        st.info("No uploaded datasets are active. Restore the synthetic dataset to explore the application.")
    for name, item in active.items():
        with st.expander(f"{name.title()} · {item.get('filename','')} · {len(item.get('clean', pd.DataFrame())):,} records", expanded=name == "transactions"):
            quality = item.get("quality", {})
            a, b, c, d = st.columns(4)
            a.metric("Records", f"{quality.get('total_records', len(item.get('clean', []))):,}")
            b.metric("Missing cells", f"{quality.get('missing_cells', 0):,}", help="Counts blanks in columns you mapped. Unmapped optional fields are shown separately.")
            c.metric("Duplicate rows", f"{quality.get('duplicate_records', 0):,}")
            d.metric("Completeness", f"{quality.get('completeness_pct', 100):.1f}%", help="Calculated over mapped columns. Optional fields you did not map do not lower this score.")
            if quality.get("invalid_records") is not None: st.metric("Invalid records flagged", f"{quality.get('invalid_records', 0):,}")
            for warning in quality.get("warnings", []): st.warning(warning)
            clean = item.get("clean")
            raw_frame = item.get("raw")
            if clean is not None:
                st.caption("Clean mapped preview (invalid and exact-duplicate rows are retained with flags; KPI/trend modules exclude them).")
                st.dataframe(clean.head(15), width="stretch", hide_index=True)
                st.download_button(f"Download cleaned {name} CSV", clean.to_csv(index=False).encode("utf-8-sig"), f"bizpulse_clean_{name}.csv", "text/csv", key=f"download_clean_{name}")
            if raw_frame is not None and not st.session_state.custom_mode:
                st.caption("Synthetic demonstration source. All values are fictional.")
    st.subheader("Saved analysis configurations")
    c1, c2 = st.columns([.7, .3])
    config_name = c1.text_input("Configuration name", placeholder="Monthly leadership review", key="config_name")
    if c2.button("Save current filters", key="save_config"):
        if not st.session_state.filter_config: st.warning("Apply filters on an analytics page before saving a configuration.")
        elif not config_name.strip(): st.warning("Enter a configuration name.")
        else:
            save_config(config_name.strip(), st.session_state.filter_config)
            st.success("Configuration saved in SQLite.")
    configs = list_configs()
    if configs: st.dataframe(pd.DataFrame([{ "name": c["name"], "created_at": c["created_at"], "filters": c["config"]} for c in configs]), width="stretch", hide_index=True)
    st.subheader("Demonstration environment")
    st.markdown(f"Built-in data is labeled **{SYNTHETIC_LABEL}**. It contains 8,000 transactions across 24 months, 650 anonymous customers, 36 products, six branches and separate monthly operating expenses.")
    if st.button("Reset uploaded data and restore demonstration data", key="reset_demo"):
        reset_demo_environment()
        st.session_state.datasets = {}
        st.session_state.custom_mode = False
        st.session_state.demo_data = load_demo_data()
        st.success("Uploaded files, saved filters, report history and analysis records were cleared from this local application. Synthetic data is active.")
        st.rerun()
    st.caption(f"Uploaded files and SQLite metadata are stored locally under `{DATA_HOME}`. API keys are not stored in SQLite.")


def main() -> None:
    inject_styles()
    initialize_state()
    pending_page = st.session_state.pop("pending_navigation", None)
    if pending_page in NAVIGATION:
        st.session_state.active_page = pending_page
        if pending_page in SIDEBAR_NAVIGATION:
            st.session_state.workspace_page = pending_page
    base_layout()
    if st.session_state.get("upload_notice"):
        st.success(st.session_state.pop("upload_notice"))
    transactions = get_transactions()
    expenses = get_dataset("expenses")
    transactions, enrichment_notes = enrich_transactions(transactions, get_dataset("products"), get_dataset("branches"))
    st.session_state.transaction_enrichment_notes = enrichment_notes
    render_top_navigation(transactions)
    demo = not st.session_state.custom_mode
    page = st.session_state.active_page
    if page == "Home": page_home(transactions, expenses, demo)
    elif page == "About Us": page_about(demo)
    elif page == "Contact Us": page_contact()
    elif page == "Executive Overview": page_overview(transactions, transactions, expenses, demo)
    elif page == "Sales Analytics": page_sales(transactions, expenses, demo)
    elif page == "Financial Analysis": page_financial(transactions, expenses, demo)
    elif page == "Product Intelligence": page_products(transactions, demo)
    elif page == "Customer Intelligence": page_customers(transactions, demo)
    elif page == "Branch Performance": page_branches(transactions, expenses, demo)
    elif page == "AI Forecasting": page_forecasting(transactions, demo)
    elif page == "Anomaly Detection": page_anomalies(transactions, expenses, demo)
    elif page == "AI Business Advisor": page_advisor(transactions, expenses, demo)
    elif page == "Reports & Exports": page_reports(transactions, expenses, demo)
    elif page == "Data Management": page_data_management(demo)
    else: page_overview(transactions, transactions, expenses, demo)
    st.markdown("<div style='text-align:center;color:#94A3B8;font-size:.72rem;margin-top:2rem'>BizPulse AI · Every insight is computed from the active dataset · Synthetic records are clearly labeled</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
