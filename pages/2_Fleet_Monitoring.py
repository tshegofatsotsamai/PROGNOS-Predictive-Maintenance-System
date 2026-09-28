import pandas as pd
import streamlit as st

from src.theme import inject_theme, kpi_html, render_header, risk_badge_html
from src.data_loader import load_feature_frames
from src.model_service import get_model_service
from src.health_score import compute_health_score, health_band
from src.selection_state import set_selected_engine

inject_theme()
render_header(
    "Fleet Monitoring",
    "Every monitored engine, ranked by predicted risk. Select one to open it in Engine Analysis.",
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

rows = []
for (_, engine_row), result in zip(latest_per_engine.iterrows(), results):
    score = compute_health_score(result.probabilities)
    rows.append({
        "Engine": int(engine_row["unit_number"]),
        "Current cycle": int(engine_row["time_cycles"]),
        "Risk": result.risk_label,
        "Health score": score,
        "Health band": health_band(score),
        "P(High)": round(result.probabilities["High"], 3),
    })

fleet_df = pd.DataFrame(rows)
risk_counts = fleet_df["Risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).astype(int)

c1, c2, c3, c4 = st.columns(4)
c1.markdown(
    kpi_html("Fleet size", len(fleet_df), "Latest cycle per engine", "accent"),
    unsafe_allow_html=True,
)
c2.markdown(kpi_html("Low risk", int(risk_counts["Low"]), "", "low"), unsafe_allow_html=True)
c3.markdown(kpi_html("Medium risk", int(risk_counts["Medium"]), "", "medium"), unsafe_allow_html=True)
c4.markdown(kpi_html("High risk", int(risk_counts["High"]), "", "high"), unsafe_allow_html=True)

st.markdown("### Engine register")
risk_filter = st.multiselect(
    "Filter by risk",
    ["Low", "Medium", "High"],
    default=["Low", "Medium", "High"],
)
filtered = fleet_df[fleet_df["Risk"].isin(risk_filter)].sort_values("Health score")

st.dataframe(
    filtered,
    width="stretch",
    hide_index=True,
    column_config={
        "Health score": st.column_config.ProgressColumn(
            "Health score", min_value=0, max_value=100, format="%.0f"
        ),
        "Risk": st.column_config.TextColumn("Risk"),
        "Health band": st.column_config.TextColumn("Health band"),
    },
)

legend = " ".join(risk_badge_html(label) for label in ["Low", "Medium", "High"])
st.markdown(
    f'<p class="pm-subtle">{len(filtered)} of {len(fleet_df)} engines shown. {legend}</p>',
    unsafe_allow_html=True,
)

st.markdown("### Open an engine")
selected_engine = st.selectbox("Engine number", sorted(fleet_df["Engine"].tolist()))
selected_row = fleet_df[fleet_df["Engine"] == selected_engine].iloc[0]
st.markdown(
    f'<div class="pm-card">Engine {int(selected_engine)} — '
    f'{risk_badge_html(selected_row["Risk"])} · health '
    f'<b>{selected_row["Health score"]:.0f}/100</b> ({selected_row["Health band"]})</div>',
    unsafe_allow_html=True,
)

col_a, col_b = st.columns(2)
with col_a:
    if st.button(f"Open engine {selected_engine} in Engine Analysis", icon=":material/precision_manufacturing:"):
        set_selected_engine(selected_engine)
        st.switch_page("pages/3_Engine_Analysis.py")
with col_b:
    if st.button(f"Explain engine {selected_engine}'s prediction", icon=":material/account_tree:"):
        set_selected_engine(selected_engine)
        st.switch_page("pages/5_Explainability.py")
