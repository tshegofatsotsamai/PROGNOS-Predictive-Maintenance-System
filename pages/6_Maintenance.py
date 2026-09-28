import pandas as pd
import streamlit as st

from src.theme import inject_theme, render_header, risk_badge_html
from src.data_loader import load_feature_frames
from src.model_service import get_model_service
from src.recommendations import get_recommendation
from src.selection_state import engine_selectbox

inject_theme()
render_header(
    "Maintenance",
    "Maintenance recommendations derived from predicted risk category — prioritised, not a substitute for technician judgement.",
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
    rec = get_recommendation(result.risk_label)
    rows.append({
        "Engine": int(engine_row["unit_number"]),
        "Risk": result.risk_label,
        "Recommended action": rec["action"],
        "Urgency": rec["urgency"],
    })

rec_df = pd.DataFrame(rows)

urgency_order = {"Immediate": 0, "Plan within upcoming cycle": 1, "Scheduled": 2}
rec_df["_sort"] = rec_df["Urgency"].map(urgency_order)
rec_df = rec_df.sort_values("_sort").drop(columns="_sort")

st.markdown("### Prioritised maintenance queue")
st.dataframe(rec_df, width='stretch', hide_index=True)

st.markdown("### Detail for a selected engine")
engine_id = engine_selectbox("Engine", rec_df["Engine"].tolist())
row = rec_df[rec_df["Engine"] == engine_id].iloc[0]
rec = get_recommendation(row["Risk"])

st.markdown(
    f"""
    <div class="pm-card pm-card-accent">
    Engine {engine_id} — {risk_badge_html(row['Risk'])}<br><br>
    <b>{rec['action']}</b> ({rec['urgency']})<br>
    {rec['detail']}
    </div>
    """,
    unsafe_allow_html=True,
)
