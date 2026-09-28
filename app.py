"""
Entry point. Owns the one allowed st.set_page_config() call and defines
navigation explicitly via st.Page/st.navigation so every page gets a real
title (no default "app" label in the sidebar), plus st.logo for the
PROGNOS wordmark shown above the nav.
"""

import streamlit as st

from src import config

st.set_page_config(
    page_title=f"{config.BRAND_NAME} — Predictive Maintenance",
    page_icon="static/logo_icon.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOGO_FULL = BASE_DIR / "static" / "logo_full.svg"
LOGO_ICON = BASE_DIR / "static" / "logo_icon.svg"


st.logo(
    "static/logo_full.svg",
    icon_image="static/logo_icon.svg",
    size="large",
)

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Fleet_Monitoring.py", title="Fleet Monitoring", icon=":material/monitoring:"),
    st.Page("pages/3_Engine_Analysis.py", title="Engine Analysis", icon=":material/precision_manufacturing:"),
    st.Page("pages/4_Risk_Analysis.py", title="Risk Analysis", icon=":material/analytics:"),
    st.Page("pages/5_Explainability.py", title="Explainability", icon=":material/account_tree:"),
    st.Page("pages/6_Maintenance.py", title="Maintenance", icon=":material/build:"),
    st.Page("pages/7_Model_Performance.py", title="Model Performance", icon=":material/query_stats:"),
    st.Page("pages/8_Live_Simulation.py", title="Live Simulation", icon=":material/play_circle:"),
    st.Page("pages/9_System_Information.py", title="System Information", icon=":material/info:"),
]

st.navigation(pages).run()
