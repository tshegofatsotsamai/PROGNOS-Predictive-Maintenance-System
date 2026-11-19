import base64
import math
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from . import config

SYSTEM_FONT_STACK = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, "
    "sans-serif"
)

RISK_BADGE_CLASS = {
    "Low": "pm-badge-low",
    "Medium": "pm-badge-medium",
    "High": "pm-badge-high",
}


def risk_color(risk_label: str) -> str:
    return {
        "Low": config.COLORS["risk_low"],
        "Medium": config.COLORS["risk_medium"],
        "High": config.COLORS["risk_high"],
    }.get(risk_label, config.COLORS["accent"])


def band_color(band: str) -> str:
    return {
        "Healthy": config.COLORS["risk_low"],
        "Degrading": config.COLORS["risk_medium"],
        "Critical": config.COLORS["risk_high"],
    }.get(band, config.COLORS["accent"])


def inject_theme():
    c = config.COLORS
    st.markdown(
        f"""
        <style>
        html, body, .stApp, [class*="css"] {{
            font-family: {SYSTEM_FONT_STACK};
        }}

        .stApp {{
            background-color: {c['background']};
            color: {c['text_primary']};
        }}

        [data-testid="stHeader"] {{
            background: {c['background']};
            border-bottom: 1px solid {c['border']};
        }}
        [data-testid="stToolbar"] {{
            background: transparent;
        }}

        .block-container {{
            padding-top: 1.35rem;
            padding-bottom: 3.2rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {c['surface_alt']};
            border-right: 1px solid {c['border']};
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 0.4rem;
        }}
        section[data-testid="stSidebar"] .stMarkdown p {{
            color: {c['text_secondary']};
        }}
        div[data-testid="stSidebarHeader"] {{
            padding-top: 1.05rem;
            padding-bottom: 0.55rem;
        }}
        div[data-testid="stSidebarHeader"] img,
        [data-testid="stLogo"] img {{
            height: 52px !important;
            max-height: 52px !important;
        }}
        div[data-testid="stSidebarNav"] {{
            padding-top: 0.35rem;
            padding-bottom: 1rem;
        }}
        ul[data-testid="stSidebarNavItems"] {{
            padding: 0 0.45rem 0.6rem 0.45rem;
            gap: 0.28rem;
        }}
        [data-testid="stSidebarNav"] li {{
            margin: 0 0 0.22rem 0;
        }}
        [data-testid="stSidebarNav"] a,
        [data-testid="stSidebarNavLink"] {{
            border-radius: 10px !important;
            padding: 0.78rem 0.9rem !important;
            min-height: 3.05rem !important;
            gap: 0.7rem !important;
            border: 1px solid transparent !important;
            font-size: 1.02rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            color: {c['text_primary']} !important;
            background: transparent !important;
        }}
        [data-testid="stSidebarNav"] a span,
        [data-testid="stSidebarNavLink"] span {{
            font-size: 1.02rem !important;
            font-weight: 600 !important;
        }}
        [data-testid="stSidebarNav"] span[data-testid="stIconMaterial"],
        [data-testid="stSidebarNav"] span[data-testid="stIconEmoji"],
        [data-testid="stSidebarNavLink"] svg {{
            font-size: 1.45rem !important;
            width: 1.45rem !important;
            height: 1.45rem !important;
            color: {c['accent']} !important;
        }}
        [data-testid="stSidebarNav"] a:hover,
        [data-testid="stSidebarNavLink"]:hover {{
            background: {c['surface']} !important;
            border-color: {c['border']} !important;
        }}
        [data-testid="stSidebarNav"] a[aria-current="page"],
        [data-testid="stSidebarNavLink"][aria-current="page"],
        [data-testid="stSidebarNavLinkActive"] {{
            background: {c['accent_soft']} !important;
            border-color: {c['accent_light']} !important;
            box-shadow: inset 3px 0 0 {c['accent']};
            color: {c['accent_dark']} !important;
            font-weight: 700 !important;
        }}

        h1, h2, h3, h4 {{
            color: {c['text_primary']};
            font-weight: 700;
            letter-spacing: -0.02em;
        }}
        h1 {{
            font-size: 1.85rem;
            margin-bottom: 0.2rem;
        }}
        h3 {{
            font-size: 1.12rem;
            margin-top: 0.4rem;
        }}

        .pgn-crumb-row {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }}
        .pgn-crumb-row .pm-eyebrow {{ margin: 0; }}
        .pgn-crumb-sep {{
            color: {c['border']};
            font-weight: 600;
        }}
        .pgn-crumb-current {{
            color: {c['text_secondary']};
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}
        .pgn-page-title {{
            margin: 0 0 0.25rem 0;
            font-size: 1.85rem;
            font-weight: 750;
            letter-spacing: -0.025em;
            color: {c['text_primary']};
        }}
        .pgn-page-sub {{
            margin: 0 0 1.15rem 0;
            max-width: 46rem;
            line-height: 1.5;
        }}

        .pm-card {{
            background-color: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 1px 2px rgba(30, 36, 40, 0.04);
        }}
        .pm-card-accent {{
            border-left: 3px solid {c['accent']};
        }}
        .pm-hero {{
            background: linear-gradient(135deg, {c['accent_soft']} 0%, {c['surface']} 62%);
            border: 1px solid {c['border']};
            border-radius: 16px;
            padding: 1.7rem 1.9rem 1.55rem 1.9rem;
        }}
        .pm-hero h1 {{
            font-size: 2.05rem;
            letter-spacing: -0.03em;
        }}

        .pm-subtle {{
            color: {c['text_secondary']};
            font-size: 0.93rem;
        }}
        .pm-eyebrow {{
            color: {c['accent']};
            font-size: 0.75rem;
            font-weight: 750;
            letter-spacing: 0.1em;
            text-transform: uppercase;
        }}

        .pgn-status-row {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            flex-wrap: wrap;
            margin: 0.85rem 0 0.2rem 0;
        }}

        .pgn-kpi {{
            background: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 0.95rem 1.05rem 0.85rem 1.05rem;
            min-height: 5.4rem;
        }}
        .pgn-kpi-label {{
            color: {c['text_secondary']};
            font-size: 0.78rem;
            font-weight: 650;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .pgn-kpi-value {{
            color: {c['text_primary']};
            font-size: 1.7rem;
            font-weight: 750;
            letter-spacing: -0.03em;
            line-height: 1.1;
        }}
        .pgn-kpi-hint {{
            color: {c['text_secondary']};
            font-size: 0.8rem;
            margin-top: 0.28rem;
        }}
        .pgn-kpi-low {{ border-top: 3px solid {c['risk_low']}; }}
        .pgn-kpi-medium {{ border-top: 3px solid {c['risk_medium']}; }}
        .pgn-kpi-high {{ border-top: 3px solid {c['risk_high']}; }}
        .pgn-kpi-accent {{ border-top: 3px solid {c['accent']}; }}

        .pgn-gauge-wrap {{
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 0.55rem 0.4rem 0.85rem 0.4rem;
            background: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 12px;
            overflow: hidden;
        }}
        .pgn-gauge-wrap img {{
            width: min(100%, 420px);
            height: auto;
        }}

        .pgn-nav-card {{
            min-height: 9.4rem;
        }}
        .pgn-icon-tile {{
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background: {c['accent_soft']};
            color: {c['accent']};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.04em;
        }}

        .pgn-prob-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.86rem;
            margin-bottom: 0.28rem;
        }}
        .pgn-prob-track {{
            height: 8px;
            background: {c['surface_muted']};
            border-radius: 99px;
            overflow: hidden;
            margin-bottom: 0.85rem;
        }}
        .pgn-prob-fill {{
            height: 100%;
            border-radius: 99px;
        }}

        .pm-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-weight: 650;
            font-size: 0.82rem;
        }}
        .pm-badge::before {{
            content: "";
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }}
        .pm-badge-low {{ background-color: {c['risk_low']}14; color: {c['risk_low']}; }}
        .pm-badge-low::before {{ background-color: {c['risk_low']}; }}
        .pm-badge-medium {{ background-color: {c['risk_medium']}18; color: {c['risk_medium']}; }}
        .pm-badge-medium::before {{ background-color: {c['risk_medium']}; }}
        .pm-badge-high {{ background-color: {c['risk_high']}14; color: {c['risk_high']}; }}
        .pm-badge-high::before {{ background-color: {c['risk_high']}; }}

        .stButton > button {{
            background-color: {c['accent']};
            color: white;
            border-radius: 8px;
            border: none;
            font-weight: 650;
            padding: 0.52rem 1.1rem;
        }}
        .stButton > button:hover {{
            background-color: {c['accent_dark']};
            color: white;
        }}
        .stButton > button[kind="secondary"] {{
            background-color: {c['surface']};
            color: {c['text_primary']};
            border: 1px solid {c['border']};
        }}

        a[data-testid="stPageLink"] {{
            border: 1px solid {c['border']};
            border-radius: 8px;
            padding: 0.42rem 0.85rem !important;
            background-color: {c['surface']};
            font-weight: 650;
        }}
        a[data-testid="stPageLink"]:hover {{
            border-color: {c['accent']};
            background-color: {c['accent_soft']};
        }}

        [data-testid="stMetricValue"] {{
            color: {c['text_primary']};
            font-weight: 750;
        }}
        [data-testid="stMetricLabel"] {{
            color: {c['text_secondary']};
        }}
        [data-testid="stMetric"] {{
            background-color: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 0.85rem 1rem 0.7rem 1rem;
        }}

        [data-testid="stDataFrame"] {{
            border: 1px solid {c['border']};
            border-radius: 10px;
            overflow: hidden;
        }}
        [data-testid="stExpander"] {{
            border: 1px solid {c['border']};
            border-radius: 10px;
            background: {c['surface']};
        }}
        div[data-testid="stVegaLiteChart"] {{
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 0.55rem 0.4rem 0.2rem 0.4rem;
            background: {c['surface']};
        }}

        hr {{
            border-color: {c['border']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(crumb: str = "", subtitle: str = ""):
    """Page identity: brand crumb, title, optional supporting line."""
    if not crumb:
        return
    st.markdown(
        f"""
        <div class="pgn-crumb-row">
            <span class="pm-eyebrow">{config.BRAND_NAME}</span>
            <span class="pgn-crumb-sep">/</span>
            <span class="pgn-crumb-current">{escape(crumb)}</span>
        </div>
        <h1 class="pgn-page-title">{escape(crumb)}</h1>
        {f'<p class="pm-subtle pgn-page-sub">{subtitle}</p>' if subtitle else ''}
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_label: str) -> str:
    css_class = RISK_BADGE_CLASS.get(risk_label, "pm-badge-medium")
    return f'<span class="pm-badge {css_class}">{escape(str(risk_label))} risk</span>'


def kpi_html(label: str, value, hint: str = "", kind: str = "accent") -> str:
    hint_html = f'<div class="pgn-kpi-hint">{hint}</div>' if hint else ""
    return f"""
        <div class="pgn-kpi pgn-kpi-{kind}">
            <div class="pgn-kpi-label">{label}</div>
            <div class="pgn-kpi-value">{value}</div>
            {hint_html}
        </div>
    """


def probability_bars_html(probabilities: dict) -> str:
    # Compact HTML (no leading indent). Streamlit markdown treats indented
    # blocks as code, which rendered these bars as a code listing.
    rows = []
    for cls in config.CLASS_ORDER:
        p = float(probabilities.get(cls, 0.0))
        color = risk_color(cls)
        rows.append(
            '<div class="pgn-prob-row">'
            f"<span>{escape(cls)}</span>"
            f'<span style="font-weight:700;color:{color}">{p:.1%}</span>'
            "</div>"
            '<div class="pgn-prob-track">'
            f'<div class="pgn-prob-fill" style="width:{p * 100:.1f}%;background:{color};"></div>'
            "</div>"
        )
    return f'<div class="pm-card">{"".join(rows)}</div>'


def _polar(cx: float, cy: float, r: float, deg: float):
    rad = math.radians(deg)
    return cx + r * math.cos(rad), cy - r * math.sin(rad)


def health_gauge_svg(score: float, title: str, band: str) -> str:
    """Semi-circular dial. Score is the existing 0–100 health score."""
    score = max(0.0, min(100.0, float(score)))
    color = band_color(band)
    track = config.COLORS["border"]
    text = config.COLORS["text_primary"]
    muted = config.COLORS["text_secondary"]
    cx, cy, r = 180.0, 168.0, 118.0
    start_deg = 180.0
    end_deg = 180.0 - (score / 100.0) * 180.0
    sx, sy = _polar(cx, cy, r, start_deg)
    ex, ey = _polar(cx, cy, r, end_deg)
    # Semicircle sweep is at most 180°, so the large-arc flag must stay 0.
    # Using score > 50 (as if this were a full circle) drew the long way
    # around below the dial for values between 50 and 100.
    value_arc = ""
    if score > 0.4:
        value_arc = (
            f'<path d="M {sx:.2f} {sy:.2f} A {r} {r} 0 0 1 {ex:.2f} {ey:.2f}" '
            f'fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"/>'
        )

    ticks = []
    for pct in (0, 25, 50, 75, 100):
        deg = 180.0 - (pct / 100.0) * 180.0
        x1, y1 = _polar(cx, cy, r - 22, deg)
        x2, y2 = _polar(cx, cy, r - 10, deg)
        lx, ly = _polar(cx, cy, r - 36, deg)
        ticks.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{muted}" stroke-width="1.4"/>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" dominant-baseline="middle" '
            f'fill="{muted}" font-size="10" font-family="{SYSTEM_FONT_STACK}">{pct}</text>'
        )

    nx, ny = _polar(cx, cy, r - 28, end_deg)
    bx, by = _polar(cx, cy, 14, end_deg + 180)
    p1 = _polar(cx, cy, 8, end_deg + 90)
    p2 = _polar(cx, cy, 8, end_deg - 90)

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 230" role="img"
         aria-label="{escape(title)} {score:.0f} out of 100">
      <path d="M {sx:.2f} {sy:.2f} A {r} {r} 0 0 1 {cx + r:.2f} {cy:.2f}"
            fill="none" stroke="{track}" stroke-width="16" stroke-linecap="round"/>
      {value_arc}
      {''.join(ticks)}
      <polygon points="{nx:.1f},{ny:.1f} {p1[0]:.1f},{p1[1]:.1f} {bx:.1f},{by:.1f} {p2[0]:.1f},{p2[1]:.1f}"
               fill="{color}"/>
      <circle cx="{cx}" cy="{cy}" r="13" fill="#FFFFFF" stroke="{color}" stroke-width="3.5"/>
      <circle cx="{cx}" cy="{cy}" r="4.5" fill="{color}"/>
      <text x="180" y="204" text-anchor="middle" fill="{text}" font-size="28"
            font-weight="750" font-family="{SYSTEM_FONT_STACK}">{score:.0f}</text>
      <text x="180" y="222" text-anchor="middle" fill="{muted}" font-size="11"
            font-weight="650" letter-spacing="1.2" font-family="{SYSTEM_FONT_STACK}">
        {escape(title.upper())} · {escape(band.upper())}
      </text>
    </svg>
    """


def render_health_gauge(score: float, title: str = "Health score", band: str = ""):
    svg = health_gauge_svg(score, title, band or "Health")
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    st.markdown(
        f'<div class="pgn-gauge-wrap"><img alt="{escape(title)}" '
        f'src="data:image/svg+xml;base64,{encoded}" /></div>',
        unsafe_allow_html=True,
    )


def _chart_base(chart):
    c = config.COLORS
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            grid=True,
            gridColor=c["border"],
            domainColor=c["border"],
            tickColor=c["border"],
            labelColor=c["text_secondary"],
            titleColor=c["text_secondary"],
            labelFont=SYSTEM_FONT_STACK,
            titleFont=SYSTEM_FONT_STACK,
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=c["text_secondary"],
            titleColor=c["text_primary"],
            labelFont=SYSTEM_FONT_STACK,
            titleFont=SYSTEM_FONT_STACK,
        )
        .properties(background=c["surface"])
    )


def render_risk_bar(counts: dict, height: int = 280):
    df = pd.DataFrame(
        {"Risk": list(counts.keys()), "Engines": [int(v) for v in counts.values()]}
    )
    color_scale = alt.Scale(
        domain=config.CLASS_ORDER,
        range=[
            config.COLORS["risk_low"],
            config.COLORS["risk_medium"],
            config.COLORS["risk_high"],
        ],
    )
    chart = (
        alt.Chart(df)
        .mark_bar(size=46, cornerRadiusEnd=4)
        .encode(
            x=alt.X("Risk:N", sort=config.CLASS_ORDER, title=None),
            y=alt.Y("Engines:Q", title="Engines"),
            color=alt.Color("Risk:N", scale=color_scale, legend=None),
            tooltip=["Risk", "Engines"],
        )
        .properties(height=height)
    )
    st.altair_chart(_chart_base(chart), width="stretch", theme=None)


def render_ranked_bar(df: pd.DataFrame, x: str, y: str, title: str = "", height: int = 340):
    color = config.COLORS["accent"]
    high = config.COLORS["risk_high"]
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y(f"{y}:N", sort="-x", title=None),
            x=alt.X(f"{x}:Q", title=title or x),
            color=alt.Color(
                f"{x}:Q",
                scale=alt.Scale(range=[color, high]),
                legend=None,
            ),
            tooltip=list(df.columns),
        )
        .properties(height=height)
    )
    st.altair_chart(_chart_base(chart), width="stretch", theme=None)


def render_line_chart(df: pd.DataFrame, y_columns, height: int = 320, y_title: str = ""):
    plot_df = df.reset_index()
    x_name = plot_df.columns[0]
    long_df = plot_df.melt(id_vars=[x_name], value_vars=y_columns, var_name="Series", value_name="Value")
    color_range = [
        config.COLORS["risk_low"],
        config.COLORS["risk_medium"],
        config.COLORS["risk_high"],
        config.COLORS["accent"],
    ][: len(list(y_columns))]
    chart = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X(f"{x_name}:Q", title=x_name.replace("_", " ")),
            y=alt.Y("Value:Q", title=y_title),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=list(y_columns), range=color_range),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[x_name, "Series", alt.Tooltip("Value:Q", format=".3f")],
        )
        .properties(height=height)
    )
    st.altair_chart(_chart_base(chart), width="stretch", theme=None)


def render_single_line(df: pd.DataFrame, y: str, height: int = 300, y_title: str = ""):
    plot_df = df.reset_index()
    x_name = plot_df.columns[0]
    chart = (
        alt.Chart(plot_df)
        .mark_line(color=config.COLORS["accent"], strokeWidth=2.3)
        .encode(
            x=alt.X(f"{x_name}:Q", title=x_name.replace("_", " ")),
            y=alt.Y(f"{y}:Q", title=y_title or y),
            tooltip=[x_name, y],
        )
        .properties(height=height)
    )
    st.altair_chart(_chart_base(chart), width="stretch", theme=None)
