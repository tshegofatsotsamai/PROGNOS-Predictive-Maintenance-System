import pandas as pd
import streamlit as st

from src import config
from src.theme import (
    inject_theme,
    kpi_html,
    render_header,
    render_line_chart,
    render_ranked_bar,
    render_risk_bar,
    risk_badge_html,
)
from src.data_loader import load_feature_frames
from src.model_service import get_model_service
from src.selection_state import engine_selectbox

inject_theme()
render_header(
    "Risk Analysis",
    "Fleet-wide risk distribution and how risk probability evolves as engines "
    "approach their most recent recorded cycle.",
)

try:
    df_train, df_test = load_feature_frames()
    service = get_model_service()
except FileNotFoundError:
    st.warning("No trained artifacts found yet. Run `python run_project.py` first.")
    st.stop()

latest_per_engine = (
    df_test.sort_values("time_cycles").groupby("unit_number").tail(1).reset_index(drop=True)
)
results = service.predict(latest_per_engine)

dist = (
    pd.Series([r.risk_label for r in results])
    .value_counts()
    .reindex(config.CLASS_ORDER)
    .fillna(0)
    .astype(int)
)

k1, k2, k3 = st.columns(3)
k1.markdown(kpi_html("Low risk", int(dist["Low"]), "Fleet at latest cycle", "low"), unsafe_allow_html=True)
k2.markdown(kpi_html("Medium risk", int(dist["Medium"]), "", "medium"), unsafe_allow_html=True)
k3.markdown(kpi_html("High risk", int(dist["High"]), "", "high"), unsafe_allow_html=True)
st.markdown(
    f'<p class="pm-subtle" style="margin-top:0.35rem;">{risk_badge_html("Low")} '
    f'{risk_badge_html("Medium")} {risk_badge_html("High")}</p>',
    unsafe_allow_html=True,
)

st.markdown("### Current fleet risk distribution")
render_risk_bar(dist.to_dict(), height=280)

st.markdown("### Average High-risk probability by engine (top 15)")
high_probs = pd.DataFrame({
    "Engine": latest_per_engine["unit_number"].astype(int).astype(str).values,
    "P(High)": [r.probabilities["High"] for r in results],
}).sort_values("P(High)", ascending=False).head(15)
render_ranked_bar(high_probs, x="P(High)", y="Engine", title="P(High)", height=420)

st.markdown("### Risk probability trend for a selected engine")
engine_id = engine_selectbox("Engine", sorted(df_test["unit_number"].unique().tolist()))
engine_df = df_test[df_test["unit_number"] == engine_id].sort_values("time_cycles")

engine_results = service.predict(engine_df)
trend_df = pd.DataFrame({
    "time_cycles": engine_df["time_cycles"].values,
    "P(Low)": [r.probabilities["Low"] for r in engine_results],
    "P(Medium)": [r.probabilities["Medium"] for r in engine_results],
    "P(High)": [r.probabilities["High"] for r in engine_results],
}).set_index("time_cycles")

render_line_chart(trend_df, ["P(Low)", "P(Medium)", "P(High)"], height=340, y_title="Probability")
st.markdown(
    '<p class="pm-subtle">Rising P(High) over time typically corresponds to '
    "degrading sensor readings as the engine approaches its last recorded cycle.</p>",
    unsafe_allow_html=True,
)
