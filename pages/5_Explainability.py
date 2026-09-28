import streamlit as st

from src import config
from src.theme import inject_theme, render_header
from src.data_loader import load_feature_frames
from src.model_service import get_model_service
from src.explainability import get_shap_service
from src.selection_state import engine_selectbox

inject_theme()
render_header(
    "Explainability",
    "SHAP explanations computed directly from the trained XGBoost model — these are not illustrative placeholders.",
)

try:
    df_train, df_test = load_feature_frames()
    service = get_model_service()
    shap_service = get_shap_service()
except FileNotFoundError:
    st.warning("No trained artifacts found yet. Run `python run_project.py` first.")
    st.stop()

st.markdown("### Why did the model make this prediction?")
engine_id = engine_selectbox("Select engine", sorted(df_test["unit_number"].unique().tolist()))
engine_df = df_test[df_test["unit_number"] == engine_id].sort_values("time_cycles")
latest_row = engine_df.tail(1)

result = service.predict_one(latest_row)
st.markdown(f"Current prediction: **{result.risk_label}** risk")

with st.spinner("Computing SHAP values for this prediction..."):
    contributions = shap_service.explain_instance(latest_row, result.risk_label, top_n=8)

st.markdown(
    f"Top features driving the **{result.risk_label}** prediction "
    f"for engine {engine_id} at cycle {int(latest_row.iloc[0]['time_cycles'])}:"
)

display_df = contributions.copy()
display_df["direction"] = display_df["shap_value"].apply(
    lambda v: f"supports {result.risk_label}" if v > 0 else f"opposes {result.risk_label}"
)
st.dataframe(
    display_df[["feature", "feature_value", "shap_value", "direction"]],
    width='stretch',
    hide_index=True,
)

st.bar_chart(contributions.set_index("feature")["shap_value"])

st.markdown("---")
st.markdown("### Global feature importance (High-risk class)")
st.markdown(
    '<p class="pm-subtle">Mean absolute SHAP value across a sample of engines, '
    "for the High-risk class — what the model relies on most overall.</p>",
    unsafe_allow_html=True,
)

if st.button("Compute global importance (sample of 100 rows)"):
    sample = df_test.sample(min(100, len(df_test)), random_state=42)
    with st.spinner("Computing global SHAP importance..."):
        global_imp = shap_service.global_importance(sample, predicted_class="High", top_n=10)
    st.bar_chart(global_imp.set_index("feature")["mean_abs_shap"])
