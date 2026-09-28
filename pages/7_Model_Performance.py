import pandas as pd
import streamlit as st

from src import config
from src.theme import inject_theme, render_header
from src.data_loader import load_metrics, load_boosts

inject_theme()
render_header(
    "Model Performance",
    "Evaluation on the untouched test_FD001 set.",
)

try:
    metrics = load_metrics()
    boosts = load_boosts()
except FileNotFoundError:
    st.warning("No trained artifacts found yet. Run `python run_project.py` first.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
col2.metric("High-risk recall", f"{metrics['test_recall']['High']:.1%}")
col3.metric("Macro-average recall", f"{sum(metrics['test_recall'].values()) / 3:.1%}")

st.markdown("### Recall by risk class")
recall_df = pd.DataFrame({
    "Risk class": config.CLASS_ORDER,
    "Recall": [metrics["test_recall"][c] for c in config.CLASS_ORDER],
})
st.dataframe(
    recall_df,
    width='stretch',
    hide_index=True,
    column_config={
        "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.0%%"),
    },
)

st.markdown("### Confusion matrix (test set)")
cm_df = pd.DataFrame(
    metrics["confusion_matrix"],
    index=[f"Actual {c}" for c in metrics["confusion_matrix_labels"]],
    columns=[f"Predicted {c}" for c in metrics["confusion_matrix_labels"]],
)
st.dataframe(cm_df, width='stretch')

st.markdown("### Decision calibration in use")
st.markdown(
    f"""
    <div class="pm-card">
    Selected configuration: <b>{boosts['selected_model_config']}</b><br>
    Medium-class decision boost: <b>{boosts['medium_boost']}</b><br>
    High-class decision boost: <b>{boosts['high_boost']}</b><br><br>
    <span class="pm-subtle">
    These boosts were tuned only on a validation split carved out of the
    training engines, then applied once to the untouched test set above —
    they were not adjusted against test-set results.
    </span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Full classification report (raw)"):
    st.json(metrics["classification_report"])
