"""Look and feel: colours, the Plotly chart template, CSS and small HTML widgets.

The colours come from a colour-blind-checked palette for dark backgrounds.
Status colours (green / yellow / orange / red) are only used for risk tiers,
and a tier is always shown with a text label next to its colour.
"""

from __future__ import annotations

import html
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ------------------------------------------------------------ colours
SURFACE = "#191919"   # chart / card background
INK = "#efefef"       # main text
INK_2 = "#9c9c9c"     # secondary text (axes, legends, notes)
GRID = "#303030"
AXIS = "#474747"

# Series colours, always used in this order (blue, orange, aqua, yellow, ...).
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
BLUE, ORANGE = SERIES[0], SERIES[1]

STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
TIER_COLORS = {"Low": STATUS["good"], "Medium": STATUS["warning"],
               "High": STATUS["serious"], "Critical": STATUS["critical"]}
TIER_ICONS = {"Low": "●", "Medium": "▲", "High": "◆", "Critical": "⬣"}

# One-hue blue scale for amounts (0 blends into the dark background).
SEQUENTIAL = [[0.0, "#222222"], [0.2, "#0e3d7e"], [0.45, "#1b64be"], [0.7, "#338ced"], [1.0, "#b6d5f8"]]
# Blue <-> red scale with a grey middle, for values between -1 and 1.
DIVERGING = [[0.0, "#1757ac"], [0.25, "#519ced"], [0.5, "#383838"], [0.75, "#eb6263"], [1.0, "#b8292a"]]

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
CSS_FILE = Path(__file__).with_name("style.css")


# ------------------------------------------------------------ Plotly template
def register_plotly_template() -> None:
    """Create the 'factory_dark' template and make it the default for every chart."""
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickcolor=AXIS,
                tickfont=dict(color=INK_2, size=11), title=dict(font=dict(color=INK_2, size=12)),
                showline=True, zeroline=False)
    pio.templates["factory_dark"] = go.layout.Template(layout=dict(
        font=dict(family=FONT, color=INK, size=12),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        colorway=SERIES,
        title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
        xaxis=axis,
        yaxis=axis,
        legend=dict(font=dict(color=INK_2, size=11), bgcolor="rgba(0,0,0,0)",
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#262626", bordercolor=AXIS, font=dict(color=INK, family=FONT)),
        hovermode="closest",
        margin=dict(l=56, r=20, t=48, b=44),
        bargap=0.25,
        barcornerradius=4,
    ))
    pio.templates.default = "factory_dark"


register_plotly_template()


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply the app template and a fixed height."""
    fig.update_layout(height=height, template="factory_dark")
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    """Display a Plotly figure full-width with our toolbar settings."""
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key, theme=None)


# ------------------------------------------------------------ HTML widgets
def inject_css() -> None:
    """Load style.css into the page."""
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str, stage: str) -> None:
    """Page title, subtitle and the analytics-stage chip (e.g. 'Descriptive')."""
    st.markdown(
        f"<div class='page-head'><div><h1>{html.escape(title)}</h1>"
        f"<div class='sub'>{html.escape(subtitle)}</div></div>"
        f"<span class='stage-chip'>{html.escape(stage)}</span></div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    """Small heading (and optional grey subtitle) above a chart."""
    markup = f"<div class='section'>{html.escape(title)}</div>"
    if subtitle:
        markup += f"<div class='section-sub'>{html.escape(subtitle)}</div>"
    st.markdown(markup, unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]], accent: list[str | None] | None = None) -> None:
    """Row of KPI tiles. items = [(label, value, note), ...]; accent = optional colour dot per tile."""
    columns = st.columns(len(items))
    for i, (column, (label, value, note)) in enumerate(zip(columns, items)):
        color = accent[i] if accent else None
        dot = f"<span class='accent' style='background:{color}'></span>" if color else ""
        value_class = "value long" if len(value) > 10 else "value"  # smaller font for long text
        column.markdown(
            f"<div class='kpi'><div class='label'>{dot}{html.escape(label)}</div>"
            f"<div class='{value_class}'>{html.escape(value)}</div>"
            f"<div class='note'>{html.escape(note)}</div></div>",
            unsafe_allow_html=True,
        )


def tier_label(tier: str) -> str:
    """'Critical' -> '⬣ Critical' (icon + text, so meaning never relies on colour alone)."""
    return f"{TIER_ICONS.get(tier, '')} {tier}"


def fmt_money(amount: float) -> str:
    """Short money format: 950 -> $950, 18800 -> $18.8k, 1770000 -> $1.77M."""
    sign = "-" if amount < 0 else ""
    amount = abs(amount)
    if amount >= 1_000_000:
        return f"{sign}${amount / 1_000_000:,.2f}M"
    if amount >= 1_000:
        return f"{sign}${amount / 1_000:,.1f}k"
    return f"{sign}${amount:,.0f}"
