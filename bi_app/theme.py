"""Dark industrial UI: validated palette, Plotly template, CSS and small widgets.

Colors come from the validated dark-mode reference palette (dataviz skill):
categorical slots 1-4 pass the adjacent CVD / normal-vision checks on #191919,
status colors are reserved for risk tiers and always shipped with a text label.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ---------------------------------------------------------------- tokens
SURFACE = "#191919"
PAGE = "#0b0b0b"
INK = "#efefef"
INK_2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
BORDER = "rgba(255,255,255,0.10)"

SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
BLUE, ORANGE, AQUA, YELLOW = SERIES[:4]

STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
TIER_COLORS = {"Low": STATUS["good"], "Medium": STATUS["warning"],
               "High": STATUS["serious"], "Critical": STATUS["critical"]}
TIER_ICONS = {"Low": "●", "Medium": "▲", "High": "◆", "Critical": "⬣"}

# Sequential (one hue, blue) stepped for a dark surface: near-zero recedes to the surface.
SEQ_DARK = [[0.0, "#222222"], [0.2, "#0e3d7e"], [0.45, "#1b64be"], [0.7, "#338ced"], [1.0, "#b6d5f8"]]
# Diverging blue <-> red with a neutral gray midpoint.
DIVERGING_DARK = [[0.0, "#1757ac"], [0.25, "#519ced"], [0.5, "#383838"], [0.75, "#eb6263"], [1.0, "#b8292a"]]

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def _register_template() -> None:
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickcolor=AXIS,
                tickfont=dict(color=INK_2, size=11), title=dict(font=dict(color=INK_2, size=12)),
                showline=True, zeroline=False)
    pio.templates["factory_dark"] = go.layout.Template(
        layout=dict(
            font=dict(family=FONT, color=INK, size=12),
            paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
            colorway=SERIES,
            title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
            xaxis=axis, yaxis=axis,
            legend=dict(font=dict(color=INK_2, size=11), bgcolor="rgba(0,0,0,0)",
                        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            hoverlabel=dict(bgcolor="#262626", bordercolor=AXIS, font=dict(color=INK, family=FONT)),
            hovermode="closest",
            margin=dict(l=56, r=20, t=48, b=44),
            bargap=0.25,
            barcornerradius=4,
        )
    )
    pio.templates.default = "factory_dark"


_register_template()


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, template="factory_dark")
    if title:
        fig.update_layout(title=dict(text=title))
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key, theme=None)


# ---------------------------------------------------------------- CSS
CSS = f"""
<style>
:root {{ --surface:{SURFACE}; --ink:{INK}; --ink2:{INK_2}; --border:{BORDER}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1480px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.page-head {{ display:flex; align-items:flex-end; justify-content:space-between;
             border-bottom:1px solid var(--border); padding-bottom:.6rem; margin-bottom:1.1rem; }}
.page-head h1 {{ font-size:1.65rem; margin:0; padding:0; font-weight:650; }}
.page-head .sub {{ color:var(--ink2); font-size:.9rem; margin-top:.15rem; }}
.stage-chip {{ font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; color:var(--ink2);
               border:1px solid var(--border); border-radius:999px; padding:.25rem .7rem; white-space:nowrap; }}
.kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:12px;
        padding:.9rem 1rem .8rem; min-height:118px; }}
.kpi .value.long {{ font-size:1.2rem; padding:.3rem 0 .2rem; overflow-wrap:anywhere; }}
.kpi .label {{ color:var(--ink2); font-size:.74rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; text-transform:uppercase; letter-spacing:.06em; }}
.kpi .value {{ font-size:1.75rem; font-weight:650; margin-top:.2rem; line-height:1.15; }}
.kpi .note {{ color:var(--ink2); font-size:.78rem; margin-top:.25rem; }}
.kpi .accent {{ display:inline-block; width:8px; height:8px; border-radius:2px; margin-right:.4rem; }}
.section {{ font-size:1.02rem; font-weight:620; margin:1.3rem 0 .15rem; }}
.section-sub {{ color:var(--ink2); font-size:.83rem; margin-bottom:.5rem; }}
.tier {{ display:inline-flex; gap:.35rem; align-items:center; font-weight:600; font-size:.8rem;
         border-radius:6px; padding:.1rem .5rem; border:1px solid var(--border); }}
.user-card {{ background:var(--surface); border:1px solid var(--border); border-radius:12px;
              padding:.75rem .9rem; margin-bottom:.6rem; }}
.user-card .name {{ font-weight:620; }}
.user-card .meta {{ color:var(--ink2); font-size:.8rem; }}
.auth-brand {{ text-align:center; margin: 3rem 0 1.2rem; }}
.auth-brand h1 {{ font-size:2rem; margin:.3rem 0 0; }}
.auth-brand p {{ color:var(--ink2); margin:.2rem 0 0; }}
.auth-logo {{ font-size:2.4rem; color:{BLUE}; }}
div[data-testid="stForm"] {{ border:none; }}
div[data-testid="stSidebarNav"] {{ padding-top:.4rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- widgets
def page_header(title: str, subtitle: str, stage: str) -> None:
    st.markdown(
        f"<div class='page-head'><div><h1>{html.escape(title)}</h1>"
        f"<div class='sub'>{html.escape(subtitle)}</div></div>"
        f"<span class='stage-chip'>{html.escape(stage)}</span></div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='section'>{html.escape(title)}</div>"
                + (f"<div class='section-sub'>{html.escape(subtitle)}</div>" if subtitle else ""),
                unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]], accent: list[str | None] | None = None) -> None:
    """items = [(label, value, note)]; optional accent swatch per tile."""
    cols = st.columns(len(items))
    for i, (col, (label, value, note)) in enumerate(zip(cols, items)):
        sw = accent[i] if accent else None
        swatch = f"<span class='accent' style='background:{sw}'></span>" if sw else ""
        col.markdown(
            f"<div class='kpi'><div class='label'>{swatch}{html.escape(label)}</div>"
            f"<div class='value{' long' if len(value) > 10 else ''}'>{html.escape(value)}</div>"
            f"<div class='note'>{html.escape(note)}</div></div>",
            unsafe_allow_html=True,
        )


def tier_label(tier: str) -> str:
    return f"{TIER_ICONS.get(tier, '')} {tier}"


def fmt_money(v: float) -> str:
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v >= 1e6:
        return f"{sign}${v / 1e6:,.2f}M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:,.1f}k"
    return f"{sign}${v:,.0f}"
