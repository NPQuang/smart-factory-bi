"""Page 2 - Root-Cause Telemetry (Diagnostic: why did it happen?).

F3  Multi-sensor drill-down: one small chart per sensor on a shared time axis,
    with failure periods shaded in red, warning limits and anomaly counts.
F4  Healthy vs. failed scatter (oil temperature vs. a chosen pressure).
+   Sensor correlation matrix (all hours, healthy hours or failed hours).
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import data, theme
from bi_app.config import SENSORS, SIGNATURE_END, SIGNATURE_MACHINE, SIGNATURE_START
from bi_app.context import ViewContext, as_date_range

DEFAULT_SENSORS = ["avg_oil_temp_c", "avg_dv_pressure_bar", "avg_tp3_bar"]
SCATTER_X_OPTIONS = ["avg_dv_pressure_bar", "avg_tp2_bar", "avg_tp3_bar", "avg_motor_current_a", "comp_active_ratio"]

# Warning limits (from machine_metadata.json) drawn on each sensor chart.
SENSOR_LIMITS = {
    "avg_oil_temp_c": [("oil_temp_warn_c", "warn"), ("oil_temp_crit_c", "crit")],
    "avg_dv_pressure_bar": [("dv_pressure_warn_bar", "warn")],
}


def sensor_name(key: str) -> str:
    """'avg_oil_temp_c' -> 'Oil temperature'."""
    return SENSORS[key][0]


def sensor_name_with_unit(key: str) -> str:
    """'avg_oil_temp_c' -> 'Oil temperature (°C)'."""
    name, unit = SENSORS[key]
    return f"{name} ({unit})"


def sensor_color(key: str) -> str:
    """Each sensor always gets the same colour."""
    return theme.SERIES[list(SENSORS).index(key) % len(theme.SERIES)]


def default_window(ctx: ViewContext) -> tuple[date, date]:
    """Zoom on the air leak (+/- 2 days) when it is inside the global date filter."""
    start = SIGNATURE_START.date() - timedelta(days=2)
    end = SIGNATURE_END.date() + timedelta(days=2)
    if ctx.start <= start and end <= ctx.end:
        return start, end
    return ctx.start, ctx.end


def render(ctx: ViewContext) -> None:
    """Draw the page for one machine and a drill-down window."""
    theme.page_header("Root-Cause Telemetry",
                      "Drill into hourly sensor behaviour around failure events.",
                      "Diagnostic · Why did it happen?")

    machine_ids = list(ctx.machine_ids)
    default_machine = machine_ids.index(SIGNATURE_MACHINE) if SIGNATURE_MACHINE in machine_ids else 0
    col_machine, col_sensors, col_window = st.columns([1, 2.2, 1.6])
    machine = col_machine.selectbox("Machine", machine_ids, index=default_machine)
    sensors = col_sensors.multiselect("Sensors", list(SENSORS), default=DEFAULT_SENSORS,
                                      format_func=sensor_name_with_unit)
    picked = col_window.date_input("Drill-down window", value=default_window(ctx),
                                   min_value=ctx.start, max_value=ctx.end, key="tele_window")
    window_start, window_end = as_date_range(picked, fallback=(ctx.start, ctx.end))

    ops = data.operations((machine,), window_start, window_end)
    if ops.empty:
        st.info("No telemetry for this machine in the chosen window.")
        return
    spec = data.machines().set_index("machine_id").loc[machine]
    episodes = data.failure_episodes(ops)

    # F3 - sensor drill-down
    theme.section("F3 · Multi-sensor drill-down",
                  "Red bands = real failure periods. Dotted lines = machine warning limits. "
                  "Drag on any panel to zoom all of them.")
    if sensors:
        theme.show(timeseries_fig(ops, sensors, episodes, spec), key="ts")
    else:
        st.info("Pick at least one sensor.")
    if machine == SIGNATURE_MACHINE and window_start <= SIGNATURE_START.date() <= window_end:
        st.caption(f"Signature event: documented Pneumatic System Air Leak on {SIGNATURE_MACHINE}, "
                   f"{SIGNATURE_START:%d %b %H:%M} - {SIGNATURE_END:%d %b %H:%M} 2020.")

    fleet_ops = data.operations(ctx.machine_ids, ctx.start, ctx.end)
    col_scatter, col_corr = st.columns([1.15, 1])
    with col_scatter:
        render_scatter(ops, fleet_ops, spec)
    with col_corr:
        render_correlation(fleet_ops)

    with st.expander("Hourly telemetry table & export"):
        columns = ["full_ts", "machine_id", "shift_name", *SENSORS,
                   "anomaly_count", "lps_alarm_count", "is_failed", "failure_name"]
        st.dataframe(ops[columns], hide_index=True, width="stretch", height=320)
        st.download_button("Download telemetry (CSV)", data.to_csv_bytes(ops[columns]),
                           f"telemetry_{machine}.csv", "text/csv", icon=":material/download:")


def render_scatter(machine_ops: pd.DataFrame, fleet_ops: pd.DataFrame, spec: pd.Series) -> None:
    """F4: controls + scatter. The toggle switches from one machine to the whole fleet."""
    theme.section("F4 · Healthy vs. failed diagnostic scatter",
                  "Failure hours separate from the healthy cloud - the signal the ML model learns.")
    col_axis, col_toggle = st.columns(2)
    x_key = col_axis.selectbox("X axis", SCATTER_X_OPTIONS, format_func=sensor_name)
    whole_fleet = col_toggle.toggle("Whole fleet, full date range", value=False,
                                    help="Compare all machines in your filter over the global date range.")
    if whole_fleet:
        theme.show(scatter_fig(fleet_ops, x_key, oil_warn=None), key="scatter")
    else:
        theme.show(scatter_fig(machine_ops, x_key, oil_warn=spec.get("oil_temp_warn_c")), key="scatter")


def render_correlation(fleet_ops: pd.DataFrame) -> None:
    """Correlation matrix with a selector for healthy / failed hours."""
    theme.section("Sensor correlation matrix", "Pearson r between hourly sensor averages.")
    regime = st.segmented_control("Regime", ["All hours", "Healthy", "Failed"], default="All hours",
                                  key="corr_regime")
    rows = fleet_ops
    if regime == "Healthy":
        rows = fleet_ops[fleet_ops["is_failed"] == 0]
    elif regime == "Failed":
        rows = fleet_ops[fleet_ops["is_failed"] == 1]

    if len(rows) < 3:
        st.info("Not enough hours in this regime.")
    else:
        theme.show(correlation_fig(rows), key="corr")


def timeseries_fig(ops: pd.DataFrame, sensors: list[str], episodes: pd.DataFrame,
                   spec: pd.Series) -> go.Figure:
    """One row per sensor + a last row with anomaly counts, all sharing the time axis."""
    row_count = len(sensors) + 1
    titles = [sensor_name_with_unit(key) for key in sensors] + ["Anomaly count (IQR outliers / h)"]
    fig = make_subplots(rows=row_count, cols=1, shared_xaxes=True, vertical_spacing=0.045,
                        subplot_titles=titles)

    for row, key in enumerate(sensors, start=1):
        name, unit = SENSORS[key]
        fig.add_trace(go.Scatter(
            x=ops["full_ts"], y=ops[key], mode="lines", name=name,
            line=dict(width=2, color=sensor_color(key)),
            hovertemplate=f"%{{x|%d %b %H:00}}<br>{name}: %{{y:.3f}} {unit}<extra></extra>",
        ), row=row, col=1)
        for spec_key, label in SENSOR_LIMITS.get(key, []):
            limit = spec.get(spec_key)
            if pd.notna(limit):
                fig.add_hline(y=float(limit), row=row, col=1, line=dict(color=theme.INK_2, width=1, dash="dot"),
                              annotation_text=f"{label} {limit:g}", annotation_font_color=theme.INK_2,
                              annotation_position="top left")

    fig.add_trace(go.Bar(x=ops["full_ts"], y=ops["anomaly_count"], marker_color=theme.INK_2, name="Anomalies",
                         hovertemplate="%{x|%d %b %H:00}<br>%{y} anomalies<extra></extra>"),
                  row=row_count, col=1)

    # Shade each failure event on every row.
    for event in episodes.itertuples(index=False):
        for row in range(1, row_count + 1):
            fig.add_vrect(x0=event.start, x1=event.end, row=row, col=1, fillcolor=theme.STATUS["critical"],
                          opacity=0.16, line_width=0, layer="below")

    fig.update_annotations(font=dict(size=12, color=theme.INK_2), selector=dict(xref="paper"))
    fig.update_layout(showlegend=False, hovermode="x unified", margin=dict(t=36))
    return theme.style_fig(fig, 175 * row_count + 40)


def scatter_fig(ops: pd.DataFrame, x_key: str, oil_warn: float | None) -> go.Figure:
    """Oil temperature vs. a chosen sensor, healthy hours in blue and failed hours in red."""
    groups = [
        # (is_failed value, label, colour, marker size, opacity)
        (0, "Healthy", theme.BLUE, 6, 0.45),
        (1, "Failed", theme.STATUS["critical"], 9, 0.9),
    ]
    fig = go.Figure()
    for flag, label, color, size, opacity in groups:
        rows = ops[ops["is_failed"] == flag]
        fig.add_trace(go.Scattergl(
            x=rows[x_key], y=rows["avg_oil_temp_c"], mode="markers", name=f"{label} ({len(rows):,} h)",
            marker=dict(color=color, size=size, opacity=opacity, line=dict(width=1, color=theme.SURFACE)),
            customdata=rows[["machine_id", "full_ts"]],
            hovertemplate=(f"<b>{label}</b> · %{{customdata[0]}}<br>%{{customdata[1]|%d %b %Y %H:00}}"
                           f"<br>{sensor_name(x_key)}: %{{x:.3f}}<br>Oil temp: %{{y:.2f}} °C<extra></extra>"),
        ))
    if oil_warn is not None and pd.notna(oil_warn):
        fig.add_hline(y=float(oil_warn), line=dict(color=theme.INK_2, width=1, dash="dot"),
                      annotation_text="oil warn", annotation_font_color=theme.INK_2)
    fig.update_layout(xaxis_title=sensor_name_with_unit(x_key), yaxis_title="Oil temperature (°C)")
    return theme.style_fig(fig, 420)


def correlation_fig(ops: pd.DataFrame) -> go.Figure:
    """Heatmap of the Pearson correlation between all sensors."""
    keys = list(SENSORS)
    corr = ops[keys].astype(float).corr().fillna(0)
    short_names = {"Oil temperature": "Oil temp", "Compressor active ratio": "COMP ratio"}
    labels = [short_names.get(sensor_name(k), sensor_name(k).replace(" pressure", "")) for k in keys]

    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels, zmin=-1, zmax=1, colorscale=theme.DIVERGING, xgap=2, ygap=2,
        text=corr.round(2).values, texttemplate="%{text:.2f}", textfont=dict(size=10, color=theme.INK),
        colorbar=dict(thickness=10, tickfont=dict(color=theme.INK_2)),
        hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True)
    fig.update_xaxes(showgrid=False, tickangle=-35, automargin=True)
    fig.update_layout(margin=dict(l=20, b=20))
    return theme.style_fig(fig, 480)
