import streamlit as st

from src import config
from src.theme import inject_theme, kpi_html, render_health_gauge
from src.data_loader import load_feature_frames, load_metrics
from src.model_service import get_model_service
from src.health_score import compute_health_score, health_band
from src.readiness import artifacts_ready, data_ready, data_sources, missing_data_groups

inject_theme()

st.markdown(
    f"""
    <div class="pm-hero">
        <div class="pm-eyebrow">Industrial equipment intelligence</div>
        <h1 style="margin-top:0.35rem; margin-bottom:0.45rem;">{config.BRAND_NAME}</h1>
        <p class="pm-subtle" style="font-size:1.02rem; max-width:640px; margin-bottom:0;">
            {config.BRAND_TAGLINE}. Predicts equipment failure risk from sensor
            telemetry, scores equipment health, explains its reasoning, and
            recommends maintenance action — built on the NASA C-MAPSS FD001
            turbofan degradation dataset.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

ready = artifacts_ready()

if ready:
    st.markdown(
        '<div class="pgn-status-row">'
        '<span class="pm-badge pm-badge-low">System ready</span>'
        '<span class="pm-subtle">Trained model and dashboard artifacts are available.</span>'
        "</div>",
        unsafe_allow_html=True,
    )
elif data_ready():
    st.markdown(
        '<div class="pgn-status-row">'
        '<span class="pm-badge pm-badge-medium">Awaiting training</span>'
        '<span class="pm-subtle">Dataset detected — run '
        "<code>python run_project.py</code> to train the model and launch "
        "the dashboard.</span></div>",
        unsafe_allow_html=True,
    )
else:
    missing = ", ".join(missing_data_groups())
    st.markdown(
        f'<div class="pgn-status-row">'
        f'<span class="pm-badge pm-badge-high">Setup needed</span>'
        f'<span class="pm-subtle">Missing dataset files: {missing}. Place them '
        "in the <code>data/</code> folder.</span></div>",
        unsafe_allow_html=True,
    )

with st.expander("Project readiness detail"):
    sources = data_sources()
    st.write("**Dataset**")
    for name, path in sources.items():
        st.write(f"- {name}: {path.name if path else 'missing'}")
    st.write(f"**Trained artifacts:** {'ready' if ready else 'missing'}")
    st.code("python run_project.py", language="bash")

if not ready:
    st.stop()

df_train, df_test = load_feature_frames()
metrics = load_metrics()
service = get_model_service()

latest_per_engine = (
    df_test.sort_values("time_cycles").groupby("unit_number").tail(1).reset_index(drop=True)
)
results = service.predict(latest_per_engine)
risk_counts = {"Low": 0, "Medium": 0, "High": 0}
health_scores = []
for r in results:
    risk_counts[r.risk_label] += 1
    health_scores.append(compute_health_score(r.probabilities))

fleet_health = sum(health_scores) / len(health_scores)
fleet_band = health_band(fleet_health)

st.markdown("### Fleet snapshot")
left, right = st.columns([1.15, 1.2], gap="large")
with left:
    render_health_gauge(fleet_health, "Fleet health", fleet_band)
    st.markdown(
        f'<p class="pm-subtle" style="text-align:center;margin:0.55rem 0 0 0;">'
        f"Mean health score across {len(health_scores)} engines at their latest recorded cycle."
        f"</p>",
        unsafe_allow_html=True,
    )
with right:
    k1, k2 = st.columns(2)
    k1.markdown(
        kpi_html("Engines monitored", len(latest_per_engine), "Latest cycle per unit", "accent"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_html("Low risk", risk_counts["Low"], "Routine monitoring", "low"),
        unsafe_allow_html=True,
    )
    k3, k4 = st.columns(2)
    k3.markdown(
        kpi_html("Medium risk", risk_counts["Medium"], "Plan inspection", "medium"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_html("High risk", risk_counts["High"], "Priority inspection", "high"),
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="pm-card pm-card-accent" style="margin-top:0.85rem;">
            <div class="pm-eyebrow">Model on held-out test set</div>
            <div style="display:flex;gap:1.6rem;margin-top:0.55rem;flex-wrap:wrap;">
                <div>
                    <div class="pgn-kpi-label">Accuracy</div>
                    <div style="font-size:1.25rem;font-weight:750;">{metrics['test_accuracy']:.1%}</div>
                </div>
                <div>
                    <div class="pgn-kpi-label">High-risk recall</div>
                    <div style="font-size:1.25rem;font-weight:750;">{metrics['test_recall']['High']:.1%}</div>
                </div>
            </div>
            <p class="pm-subtle" style="margin:0.7rem 0 0 0;">
                See Model Performance for the full evaluation breakdown.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### Explore the system")
nav_cols = st.columns(4)
nav_items = [
    ("FM", "pages/2_Fleet_Monitoring.py", "Fleet Monitoring",
     "See every engine at a glance, ranked by risk.", ":material/monitoring:"),
    ("EA", "pages/3_Engine_Analysis.py", "Engine Analysis",
     "Investigate one engine's sensors and prediction.", ":material/precision_manufacturing:"),
    ("EX", "pages/5_Explainability.py", "Explainability",
     "See exactly why the model reached its prediction.", ":material/account_tree:"),
    ("MN", "pages/6_Maintenance.py", "Maintenance",
     "Prioritised, risk-driven maintenance guidance.", ":material/build:"),
]
for col, (abbrev, page_path, label, desc, icon) in zip(nav_cols, nav_items):
    with col:
        st.markdown(
            f"""
            <div class="pm-card pgn-nav-card">
                <div class="pgn-icon-tile">{abbrev}</div>
                <div style="font-weight:750; margin-top:0.7rem;">{label}</div>
                <div class="pm-subtle" style="margin-top:0.3rem;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link(page_path, label=f"Open {label}", icon=icon)

st.markdown("")
st.markdown(
    """
    <p class="pm-subtle">
    This is a decision-support tool built on a supervised classification
    model trained on historical run-to-failure data. It estimates
    failure-risk category and does not perform a physical diagnosis of
    equipment condition.
    </p>
    """,
    unsafe_allow_html=True,
)
