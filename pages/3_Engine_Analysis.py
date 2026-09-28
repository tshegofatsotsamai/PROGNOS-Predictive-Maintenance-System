import streamlit as st

from src import config
from src.theme import (
    inject_theme,
    kpi_html,
    probability_bars_html,
    render_header,
    render_health_gauge,
    render_single_line,
    risk_badge_html,
)
from src.data_loader import load_feature_frames
from src.model_service import get_model_service
from src.health_score import compute_health_score, health_band
from src.recommendations import get_recommendation
from src.selection_state import engine_selectbox

inject_theme()
render_header(
    "Engine Analysis",
    "Investigate one engine's sensor history and current predicted risk.",
)

try:
    df_train, df_test = load_feature_frames()
    service = get_model_service()
except FileNotFoundError:
    st.warning("No trained artifacts found yet. Run `python run_project.py` first.")
    st.stop()

engine_ids = sorted(df_test["unit_number"].unique().tolist())
engine_id = engine_selectbox("Select engine", engine_ids)

engine_df = df_test[df_test["unit_number"] == engine_id].sort_values("time_cycles")
latest_row = engine_df.tail(1)

result = service.predict_one(latest_row)
score = compute_health_score(result.probabilities)
band = health_band(score)
rec = get_recommendation(result.risk_label)
cycle = int(latest_row.iloc[0]["time_cycles"])

gauge_col, info_col = st.columns([1.1, 1.15], gap="large")
with gauge_col:
    render_health_gauge(score, "Equipment health", band)
with info_col:
    a, b = st.columns(2)
    a.markdown(
        f'<div class="pm-card">Current risk<br>{risk_badge_html(result.risk_label)}</div>',
        unsafe_allow_html=True,
    )
    b.markdown(
        kpi_html("Current cycle", cycle, f"Engine {int(engine_id)}", "accent"),
        unsafe_allow_html=True,
    )
    st.markdown("##### Predicted probabilities")
    st.markdown(probability_bars_html(result.probabilities), unsafe_allow_html=True)

st.markdown("### Sensor trend over recorded cycles")
sensor_choice = st.selectbox("Sensor", config.SENSOR_COLUMNS, index=1)
sensor_series = engine_df.set_index("time_cycles")[[sensor_choice]]
render_single_line(sensor_series, sensor_choice, height=320, y_title=sensor_choice)

st.markdown("### Maintenance recommendation")
st.markdown(
    f"""
    <div class="pm-card pm-card-accent">
    <div class="pm-eyebrow">{rec['urgency']}</div>
    <div style="font-weight:750;margin-top:0.35rem;">{rec['action']}</div>
    <p class="pm-subtle" style="margin:0.55rem 0 0 0;">{rec['detail']}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="pm-subtle">For why the model reached this prediction, see the '
    "Explainability page.</p>",
    unsafe_allow_html=True,
)
