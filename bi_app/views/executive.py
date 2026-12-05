"""Page 1 - Executive Overview (Descriptive: what happened?).

F1  KPI scorecard driven by the global Plant / Machine / Date / Shift filters.
F2  Failure-mode Pareto chart (which causes make up 80 % of the downtime cost).
+   Fleet downtime heatmap (machine x day) and daily availability trend.
"""

from __future__ import annotations

import textwrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import data, theme
from bi_app.context import ViewContext


def render(ctx: ViewContext) -> None:
    """Draw the page for the current filter selection."""
    theme.page_header("Executive Overview",
                      f"Fleet performance · {ctx.start:%d %b %Y} - {ctx.end:%d %b %Y} · "
                      f"{len(ctx.machine_ids)} machine(s) · shifts: {', '.join(ctx.shifts)}",
                      "Descriptive · What happened?")

    all_shifts_ops = data.operations(ctx.machine_ids, ctx.start, ctx.end)
    if all_shifts_ops.empty:
        st.info("No operations in the selected window.")
        return
    ops = all_shifts_ops[all_shifts_ops["shift_name"].isin(ctx.shifts)]

    # Build failure events on all shifts (so a night-shift cut does not split an event),
    # then keep the events that started in a selected shift.
    episodes = data.failure_episodes(all_shifts_ops)
    episodes = episodes[episodes["start_shift"].isin(ctx.shifts)]

    preds = data.predictions_for_dates(ctx.machine_ids, ctx.start, ctx.end)
    if not preds.empty:
        preds = preds[preds["shift_name"].isin(ctx.shifts)]

    render_kpis(ops, episodes, preds)

    col_pareto, col_heatmap = st.columns([1.05, 1])
    with col_pareto:
        theme.section("F2 · Failure-mode Pareto", "Which root causes drive 80% of downtime cost?")
        pareto = pareto_table(ops)
        if pareto.empty:
            st.success("No failure hours in this slice.")
        else:
            theme.show(pareto_fig(pareto), key="pareto")
    with col_heatmap:
        theme.section("Fleet downtime heatmap", "Downtime hours per machine per day - brighter is worse.")
        theme.show(heatmap_fig(ops), key="heatmap")

    theme.section("Daily availability trend", "Average hourly availability per machine and day.")
    theme.show(trend_fig(ops, ctx.machine_ids), key="trend")

    render_event_log(ops, episodes)


def render_kpis(ops: pd.DataFrame, episodes: pd.DataFrame, preds: pd.DataFrame) -> None:
    """F1: five KPI tiles."""
    total_hours = len(ops)
    failed_hours = int(ops["is_failed"].sum())
    failure_count = len(episodes)
    # MTBF = healthy running hours divided by the number of failure events.
    mtbf = (total_hours - failed_hours) / failure_count if failure_count else None
    downtime_hours = ops["downtime_mins"].sum() / 60
    alert_count = int(preds["risk_tier"].isin(["High", "Critical"]).sum()) if not preds.empty else 0

    theme.kpi_row([
        ("Fleet availability", f"{ops['availability_pct'].mean() * 100:.2f}%",
         f"{total_hours:,} machine-hours observed"),
        ("Failure events", f"{failure_count}", f"{failed_hours:,} failed hours"),
        ("MTBF", f"{mtbf:,.0f} h" if mtbf is not None else "-", "healthy hours per failure event"),
        ("Downtime cost", theme.fmt_money(ops["estimated_cost_usd"].sum()), f"{downtime_hours:,.1f} h of downtime"),
        ("High/Critical alerts", f"{alert_count:,}", "risk-scored hours"),
    ])


def pareto_table(ops: pd.DataFrame) -> pd.DataFrame:
    """Downtime cost per failure mode, biggest first, with the cumulative share."""
    pareto = (ops[ops["is_failed"] == 1]
              .groupby("failure_name", as_index=False)
              .agg(cost_usd=("estimated_cost_usd", "sum"), hours=("is_failed", "size"))
              .sort_values("cost_usd", ascending=False))
    pareto["cum_pct"] = pareto["cost_usd"].cumsum() / pareto["cost_usd"].sum() * 100
    return pareto


def pareto_fig(pareto: pd.DataFrame) -> go.Figure:
    """Cost bars on top, cumulative % line below (two panels instead of a dual y-axis)."""
    labels = ["<br>".join(textwrap.wrap(name, 16)) for name in pareto["failure_name"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    fig.add_trace(go.Bar(
        x=labels, y=pareto["cost_usd"], marker_color=theme.BLUE,
        customdata=pareto[["hours", "cum_pct"]],
        hovertemplate=("<b>%{x}</b><br>Cost $%{y:,.0f}<br>%{customdata[0]} failed hours"
                       "<br>Cumulative %{customdata[1]:.1f}%<extra></extra>"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=labels, y=pareto["cum_pct"], mode="lines+markers+text",
        line=dict(color=theme.ORANGE, width=2), marker=dict(size=8),
        text=[f"{pct:.0f}%" for pct in pareto["cum_pct"]], textposition="top center",
        textfont=dict(color=theme.INK_2, size=11),
        hovertemplate="<b>%{x}</b><br>Cumulative %{y:.1f}%<extra></extra>",
    ), row=2, col=1)
    fig.add_hline(y=80, row=2, col=1, line=dict(color=theme.INK_2, width=1, dash="dot"),
                  annotation_text="80%", annotation_font_color=theme.INK_2, annotation_position="bottom right")
    fig.update_yaxes(title_text="Cost ($)", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Cum. %", range=[0, 135], ticksuffix="%", row=2, col=1)
    fig.update_xaxes(tickangle=0, tickfont=dict(size=10))
    fig.update_layout(showlegend=False, margin=dict(b=70))
    return theme.style_fig(fig, 420)


def heatmap_fig(ops: pd.DataFrame) -> go.Figure:
    """Downtime hours per machine (rows) and day (columns)."""
    grid = (ops.assign(downtime_h=ops["downtime_mins"] / 60)
            .pivot_table(index="machine_id", columns="date_val", values="downtime_h",
                         aggfunc="sum", fill_value=0))
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=grid.columns, y=grid.index, colorscale=theme.SEQUENTIAL, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="h", font=dict(color=theme.INK_2)),
                      tickfont=dict(color=theme.INK_2), thickness=10),
        hovertemplate="<b>%{y}</b><br>%{x|%d %b %Y}<br>Downtime %{z:.1f} h<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return theme.style_fig(fig, 420)


def trend_fig(ops: pd.DataFrame, machine_ids: tuple[str, ...]) -> go.Figure:
    """One availability line per machine."""
    daily = ops.groupby(["date_val", "machine_id"], as_index=False)["availability_pct"].mean()
    # Colour is picked from the full machine list, so a machine keeps its colour when others are filtered out.
    all_machine_ids = sorted(data.machines()["machine_id"])

    fig = go.Figure()
    for machine_id in sorted(machine_ids):
        rows = daily[daily["machine_id"] == machine_id]
        if rows.empty:
            continue
        color = theme.SERIES[all_machine_ids.index(machine_id) % len(theme.SERIES)]
        fig.add_trace(go.Scatter(
            x=rows["date_val"], y=rows["availability_pct"] * 100, name=machine_id, mode="lines",
            line=dict(width=2, color=color),
            hovertemplate=f"<b>{machine_id}</b><br>%{{x|%d %b %Y}}<br>%{{y:.2f}}%<extra></extra>",
        ))
    fig.update_layout(hovermode="x unified", yaxis_title="Availability (%)")
    return theme.style_fig(fig, 320)


def render_event_log(ops: pd.DataFrame, episodes: pd.DataFrame) -> None:
    """Expandable table of failure events with CSV downloads."""
    with st.expander("Failure event log & data export"):
        st.dataframe(
            episodes.round({"cost_usd": 0, "downtime_hrs": 1}), hide_index=True, width="stretch",
            column_config={
                "cost_usd": st.column_config.NumberColumn("Cost ($)", format="$%d"),
                "start": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm"),
                "end": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm"),
            },
        )
        col_events, col_ops = st.columns(2)
        col_events.download_button("Download failure events (CSV)", data.to_csv_bytes(episodes),
                                   "failure_events.csv", "text/csv", icon=":material/download:")
        col_ops.download_button("Download filtered fact_operations (CSV)", data.to_csv_bytes(ops),
                                "fact_operations_filtered.csv", "text/csv", icon=":material/download:")
