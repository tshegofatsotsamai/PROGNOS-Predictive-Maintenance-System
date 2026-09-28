import streamlit as st

from src.theme import inject_theme, render_header

inject_theme()
render_header(
    "System Information",
    "Dataset, architecture, and operational notes for this decision-support system.",
)

st.markdown("### Dataset")
st.markdown(
    """
    <div class="pm-card">
    NASA C-MAPSS turbofan engine degradation dataset, subset FD001: 100
    training engines run to failure, 100 test engines cut off before
    failure, one operating condition, one fault mode. Remaining Useful
    Life (RUL) is used to construct Low/Medium/High risk categories;
    RUL itself is not supplied to the model as a feature.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Architecture")
st.markdown(
    """
    <div class="pm-card">
    <code>src/preprocessing.py</code> — RUL construction and rolling-window
    feature engineering, shared by training and inference.<br>
    <code>src/train.py</code> — trains the model once and saves artifacts;
    not re-run when the app starts.<br>
    <code>src/model_service.py</code> — loads the saved model and serves
    predictions to every page.<br>
    <code>src/health_score.py</code> — converts probabilities into a
    reproducible 0–100 score.<br>
    <code>src/explainability.py</code> — SHAP TreeExplainer over the actual
    trained model.<br>
    <code>src/recommendations.py</code> — risk label &rarr; maintenance
    recommendation text.<br>
    <code>src/simulation.py</code> — sequential replay logic for Live
    Simulation, reusing the same services as the rest of the app.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### System notes")
st.markdown(
    """
    <div class="pm-card">
    <b>Scope:</b> this is a decision-support tool built on historical
    simulation data (C-MAPSS), not a connected industrial monitoring
    system. The Live Simulation page replays real historical cycles — it
    is not live telemetry.<br><br>
    <b>Risk labelling:</b> Low/Medium/High is a supervised classification
    output, not a certified physical diagnosis. A qualified technician
    should verify any High-risk flag before maintenance action is taken.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Installation")
st.code(
    "pip install -r requirements.txt\n"
    "# place FD001 train/test/RUL files in data/ (.csv or original .txt)\n"
    "python run_project.py",
    language="bash",
)
