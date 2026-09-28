import time

import pandas as pd
import streamlit as st

from src import config
from src.theme import inject_theme, render_header, render_single_line, risk_badge_html
from src.data_loader import load_feature_frames
from src.simulation import EngineSimulation

inject_theme()
render_header(
    "Live Simulation",
    "Replay a selected engine's recorded cycles through the same prediction pipeline used across the system.",
)
st.markdown(
    """
    <div class="pm-card">
    <b>This is a simulation, not live telemetry.</b> C-MAPSS is historical
    data — there is no physical machine reporting in real time. This page
    replays a selected engine's <b>actual recorded cycles, in order</b>,
    through the same prediction, health-score and recommendation logic used
    everywhere else in this system. No sensor data is generated or randomised.
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("")

try:
    _, df_test = load_feature_frames()
except FileNotFoundError:
    st.warning("No trained artifacts found yet. Run `python run_project.py` first.")
    st.stop()

engine_id = st.selectbox(
    "Select engine to simulate",
    sorted(df_test["unit_number"].unique().tolist()),
)
engine_df = df_test[df_test["unit_number"] == engine_id]

# Keep the simulation object itself in session state so its previous-risk state
# survives Streamlit reruns. Recreating it on every rerun made risk_changed useless.
if "sim_engine_id" not in st.session_state or st.session_state.sim_engine_id != engine_id:
    st.session_state.sim_engine_id = engine_id
    st.session_state.sim_index = 0
    st.session_state.sim_running = False
    st.session_state.sim_history = []
    st.session_state.simulator = EngineSimulation(engine_df, config.SENSOR_COLUMNS)

sim = st.session_state.simulator

col_a, col_b, col_c, col_d = st.columns(4)
if col_a.button("Start / Resume", icon=":material/play_arrow:"):
    st.session_state.sim_running = True
if col_b.button("Pause", icon=":material/pause:"):
    st.session_state.sim_running = False
if col_c.button("Restart", icon=":material/replay:"):
    st.session_state.sim_index = 0
    st.session_state.sim_running = False
    st.session_state.sim_history = []
    sim.reset()
speed = col_d.slider("Speed (s/cycle)", 0.1, 2.0, 0.5, 0.1)

progress_slot = st.empty()
metrics_slot = st.empty()
chart_slot = st.empty()
log_slot = st.empty()


def render(index):
    step = sim.step(index)

    # Avoid duplicating the current cycle when Streamlit reruns while paused or
    # because another widget changed.
    if (
        not st.session_state.sim_history
        or st.session_state.sim_history[-1]["cycle"] != step.cycle
    ):
        st.session_state.sim_history.append({
            "cycle": step.cycle,
            "health_score": step.health_score,
            "risk": step.risk_label,
        })

    progress_slot.progress(
        (index + 1) / len(sim),
        text=f"Cycle {step.cycle} ({index + 1}/{len(sim)})",
    )

    with metrics_slot.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            f"**Risk**<br>{risk_badge_html(step.risk_label)}",
            unsafe_allow_html=True,
        )
        c2.metric("Health score", f"{step.health_score:.0f}/100", help=step.health_band)
        c3.metric("Confidence", f"{max(step.probabilities.values()):.1%}")
        c4.metric("Recommendation", step.recommendation["urgency"])

        if step.risk_changed:
            st.warning(f"Risk state changed to **{step.risk_label}** at cycle {step.cycle}.")

    hist_df = pd.DataFrame(st.session_state.sim_history).set_index("cycle")
    with chart_slot.container():
        render_single_line(hist_df[["health_score"]], "health_score", height=280, y_title="Health score")

    with log_slot.container():
        st.markdown(f"**Maintenance guidance:** {step.recommendation['detail']}")


render(st.session_state.sim_index)

if st.session_state.sim_running and st.session_state.sim_index < len(sim) - 1:
    time.sleep(speed)
    st.session_state.sim_index += 1
    st.rerun()
elif st.session_state.sim_index >= len(sim) - 1:
    st.session_state.sim_running = False
    st.success("Simulation reached the last recorded cycle for this engine.")
