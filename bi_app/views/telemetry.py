"""Page 2 — Root-Cause Telemetry (Diagnostic: why did it happen?).

F3  Multi-sensor time-series drill-down (small multiples, shared time axis) with
    failure-window shading, machine-spec thresholds and anomaly counts.
F4  Healthy vs. failed diagnostic scatter (Oil temperature vs. a chosen pressure).
+   Sensor correlation matrix (healthy vs. failed regimes).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import data, theme
from bi_app.config import SENSORS, SIGNATURE_END, SIGNATURE_MACHINE, SIGNATURE_START
from bi_app.context import ViewContext

DEFAULT_SENSORS = ["avg_oil_temp_c", "avg_dv_pressure_bar", "avg_tp3_bar"]


def _default_window(ctx: ViewContext) -> tuple[date, date]:
    s, e = SIGNATURE_START.date() - timedelta(days=2), SIGNATURE_END.date() + timedelta(days=2)
    if ctx.start <= s and e <= ctx.end:
        return s, e
    return ctx.start, ctx.end


def render(ctx: ViewContext) -> None:
    theme.page_header("Root-Cause Telemetry",
                      "Drill into hourly sensor behaviour around failure events.",
                      "Diagnostic · Why did it happen?")

    ids = list(ctx.machine_ids)
    c1, c2, c3 = st.columns([1, 2.2, 1.6])
    machine = c1.selectbox("Machine", ids, index=ids.index(SIGNATURE_MACHINE) if SIGNATURE_MACHINE in ids else 0)
    sensors = c2.multiselect("Sensors", list(SENSORS), default=DEFAULT_SENSORS,
                             format_func=lambda k: f"{SENSORS[k][0]} ({SENSORS[k][1]})")
    win = c3.date_input("Drill-down window", value=_default_window(ctx),
                        min_value=ctx.start, max_value=ctx.end, key="tele_window")
    w_start, w_end = win if isinstance(win, tuple) and len(win) == 2 else (ctx.start, ctx.end)

    ops = data.operations((machine,), w_start, w_end)
    if ops.empty:
        st.info("No telemetry for this machine in the chosen window.")
        return
    spec = data.machines().set_index("machine_id").loc[machine]
    episodes = data.failure_episodes(ops)

    # ---------------------------------------------------------- F3 time-series
    theme.section("F3 · Multi-sensor drill-down",
                  "Red bands = ground-truth failure intervals. Dotted lines = machine-spec warning limits. "
                  "Drag on any panel to zoom all of them.")
    if not sensors:
        st.info("Pick at least one sensor.")
    else:
        theme.show(_timeseries_fig(ops, sensors, episodes, spec), key="ts")
    if machine == SIGNATURE_MACHINE and w_start <= SIGNATURE_START.date() <= w_end:
        st.caption(f"Signature event: documented Pneumatic System Air Leak on {SIGNATURE_MACHINE}, "
                   f"{SIGNATURE_START:%d %b %H:%M} – {SIGNATURE_END:%d %b %H:%M} 2020.")

    # ---------------------------------------------------------- F4 scatter + correlation
    left, right = st.columns([1.15, 1])
    with left:
        theme.section("F4 · Healthy vs. failed diagnostic scatter",
                      "Failure hours separate from the healthy cloud — the signal the ML model learns.")
        s1, s2 = st.columns(2)
        x_key = s1.selectbox("X axis", ["avg_dv_pressure_bar", "avg_tp2_bar", "avg_tp3_bar", "avg_motor_current_a",
                                        "comp_active_ratio"], format_func=lambda k: SENSORS[k][0])
        fleet = s2.toggle("Whole fleet, full date range", value=False,
                          help="Compare all machines in your filter over the global date range.")
        sc = data.operations(ctx.machine_ids, ctx.start, ctx.end) if fleet else ops
        theme.show(_scatter_fig(sc, x_key, None if fleet else spec), key="scatter")
    with right:
        theme.section("Sensor correlation matrix", "Pearson r between hourly sensor averages.")
        regime = st.segmented_control("Regime", ["All hours", "Healthy", "Failed"], default="All hours",
                                      key="corr_regime")
        base = data.operations(ctx.machine_ids, ctx.start, ctx.end)
        if regime == "Healthy":
            base = base[base["is_failed"] == 0]
        elif regime == "Failed":
            base = base[base["is_failed"] == 1]
        if len(base) < 3:
            st.info("Not enough hours in this regime.")
        else:
            theme.show(_corr_fig(base), key="corr")

    with st.expander("Hourly telemetry table & export"):
        cols = ["full_ts", "machine_id", "shift_name", *SENSORS, "anomaly_count", "lps_alarm_count",
                "is_failed", "failure_name"]
        st.dataframe(ops[cols], hide_index=True, width="stretch", height=320)
        st.download_button("Download telemetry (CSV)", data.to_csv_bytes(ops[cols]),
                           f"telemetry_{machine}.csv", "text/csv", icon=":material/download:")


def _timeseries_fig(ops: pd.DataFrame, sensors: list[str], episodes: pd.DataFrame, spec) -> go.Figure:
    n = len(sensors) + 1
    titles = [f"{SENSORS[s][0]} ({SENSORS[s][1]})" for s in sensors] + ["Anomaly count (IQR outliers / h)"]
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.045, subplot_titles=titles)
    limits = {"avg_oil_temp_c": [("oil_temp_warn_c", "warn"), ("oil_temp_crit_c", "crit")],
              "avg_dv_pressure_bar": [("dv_pressure_warn_bar", "warn")]}
    for i, s in enumerate(sensors, start=1):
        name, unit = SENSORS[s]
        fig.add_trace(go.Scatter(x=ops["full_ts"], y=ops[s], mode="lines", name=name,
                                 line=dict(width=2, color=theme.SERIES[list(SENSORS).index(s) % 8]),
                                 hovertemplate=f"%{{x|%d %b %H:00}}<br>{name}: %{{y:.3f}} {unit}<extra></extra>"),
                      row=i, col=1)
        for key, label in limits.get(s, []):
            val = spec.get(key)
            if pd.notna(val):
                fig.add_hline(y=float(val), row=i, col=1, line=dict(color=theme.INK_2, width=1, dash="dot"),
                              annotation_text=f"{label} {val:g}", annotation_font_color=theme.INK_2,
                              annotation_position="top left")
    fig.add_trace(go.Bar(x=ops["full_ts"], y=ops["anomaly_count"], marker_color=theme.INK_2,
                         name="Anomalies", hovertemplate="%{x|%d %b %H:00}<br>%{y} anomalies<extra></extra>"),
                  row=n, col=1)
    for ep in episodes.itertuples(index=False):
        for r in range(1, n + 1):
            fig.add_vrect(x0=ep.start, x1=ep.end, row=r, col=1, fillcolor=theme.STATUS["critical"],
                          opacity=0.16, line_width=0, layer="below")
    fig.update_annotations(font=dict(size=12, color=theme.INK_2), selector=dict(xref="paper"))
    fig.update_layout(showlegend=False, hovermode="x unified", margin=dict(t=36))
    return theme.style_fig(fig, 175 * n + 40)


def _scatter_fig(df: pd.DataFrame, x_key: str, spec) -> go.Figure:
    fig = go.Figure()
    for flag, label, color, size, alpha in ((0, "Healthy", theme.BLUE, 6, 0.45),
                                           (1, "Failed", theme.STATUS["critical"], 9, 0.9)):
        d = df[df["is_failed"] == flag]
        fig.add_trace(go.Scattergl(
            x=d[x_key], y=d["avg_oil_temp_c"], mode="markers", name=f"{label} ({len(d):,} h)",
            marker=dict(color=color, size=size, opacity=alpha, line=dict(width=1, color=theme.SURFACE)),
            customdata=d[["machine_id", "full_ts"]],
            hovertemplate=(f"<b>{label}</b> · %{{customdata[0]}}<br>%{{customdata[1]|%d %b %Y %H:00}}"
                           f"<br>{SENSORS[x_key][0]}: %{{x:.3f}}<br>Oil temp: %{{y:.2f}} °C<extra></extra>"),
        ))
    if spec is not None and pd.notna(spec.get("oil_temp_warn_c")):
        fig.add_hline(y=float(spec["oil_temp_warn_c"]), line=dict(color=theme.INK_2, width=1, dash="dot"),
                      annotation_text="oil warn", annotation_font_color=theme.INK_2)
    fig.update_layout(xaxis_title=f"{SENSORS[x_key][0]} ({SENSORS[x_key][1]})", yaxis_title="Oil temperature (°C)")
    return theme.style_fig(fig, 420)


def _corr_fig(df: pd.DataFrame) -> go.Figure:
    cols = list(SENSORS)
    corr = df[cols].astype(float).corr().fillna(0)
    labels = [SENSORS[c][0].replace(" pressure", "").replace("Compressor active ratio", "COMP ratio")
              .replace("Oil temperature", "Oil temp") for c in cols]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=theme.DIVERGING_DARK, xgap=2, ygap=2,
        text=corr.round(2).values, texttemplate="%{text:.2f}", textfont=dict(size=10, color=theme.INK),
        colorbar=dict(thickness=10, tickfont=dict(color=theme.INK_2)),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_xaxes(showgrid=False, tickangle=-35, automargin=True)
    fig.update_layout(margin=dict(l=20, b=20))
    return theme.style_fig(fig, 480)
