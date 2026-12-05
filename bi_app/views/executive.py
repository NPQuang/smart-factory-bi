"""Page 1 — Executive Overview (Descriptive: what happened?).

F1  Executive KPI scorecard driven by the global Plant / Machine / Date / Shift filters.
F2  Failure-mode Pareto (80/20 cost breakdown).
+   Fleet downtime heatmap (machine x day) and daily availability trend.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import data, theme
from bi_app.context import ViewContext


def render(ctx: ViewContext) -> None:
    theme.page_header("Executive Overview",
                      f"Fleet performance · {ctx.start:%d %b %Y} – {ctx.end:%d %b %Y} · "
                      f"{len(ctx.machine_ids)} machine(s) · shifts: {', '.join(ctx.shifts)}",
                      "Descriptive · What happened?")

    ops_all = data.operations(ctx.machine_ids, ctx.start, ctx.end)
    if ops_all.empty:
        st.info("No operations in the selected window.")
        return
    ops = ops_all[ops_all["shift_name"].isin(ctx.shifts)]
    episodes = data.failure_episodes(ops_all)
    episodes = episodes[episodes["start_shift"].isin(ctx.shifts)]
    preds = data.predictions_for_dates(ctx.machine_ids, ctx.start, ctx.end)
    preds = preds[preds["shift_name"].isin(ctx.shifts)] if not preds.empty else preds

    # ---------------------------------------------------------- F1 KPI scorecard
    total_hours = len(ops)
    failed_hours = int(ops["is_failed"].sum())
    n_failures = len(episodes)
    mtbf = (total_hours - failed_hours) / n_failures if n_failures else float("nan")
    downtime_h = ops["downtime_mins"].sum() / 60
    cost = ops["estimated_cost_usd"].sum()
    alerts = int(preds["risk_tier"].isin(["High", "Critical"]).sum()) if not preds.empty else 0

    theme.kpi_row([
        ("Fleet availability", f"{ops['availability_pct'].mean() * 100:.2f}%",
         f"{total_hours:,} machine-hours observed"),
        ("Failure events", f"{n_failures}", f"{failed_hours:,} failed hours"),
        ("MTBF", f"{mtbf:,.0f} h" if n_failures else "—", "healthy hours per failure event"),
        ("Downtime cost", theme.fmt_money(cost), f"{downtime_h:,.1f} h of downtime"),
        ("High/Critical alerts", f"{alerts:,}", "risk-scored hours"),
    ])

    # ---------------------------------------------------------- F2 Pareto + heatmap
    left, right = st.columns([1.05, 1])
    with left:
        theme.section("F2 · Failure-mode Pareto", "Which root causes drive 80% of downtime cost?")
        pareto = (ops[ops["is_failed"] == 1]
                  .groupby("failure_name", as_index=False)
                  .agg(cost_usd=("estimated_cost_usd", "sum"), hours=("is_failed", "size"))
                  .sort_values("cost_usd", ascending=False))
        if pareto.empty:
            st.success("No failure hours in this slice.")
        else:
            pareto["cum_pct"] = pareto["cost_usd"].cumsum() / pareto["cost_usd"].sum() * 100
            theme.show(_pareto_fig(pareto), key="pareto")
    with right:
        theme.section("Fleet downtime heatmap", "Downtime hours per machine per day — brighter is worse.")
        theme.show(_heatmap_fig(ops), key="heatmap")

    theme.section("Daily availability trend", "Average hourly availability per machine and day.")
    daily = (ops.groupby(["date_val", "machine_id"], as_index=False)["availability_pct"].mean())
    fig = go.Figure()
    all_ids = sorted(data.machines()["machine_id"])  # colour follows the machine, not the filter
    for mid in sorted(ctx.machine_ids):
        d = daily[daily["machine_id"] == mid]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(x=d["date_val"], y=d["availability_pct"] * 100, name=mid, mode="lines",
                                 line=dict(width=2, color=theme.SERIES[all_ids.index(mid) % 8]),
                                 hovertemplate=f"<b>{mid}</b><br>%{{x|%d %b %Y}}<br>%{{y:.2f}}%<extra></extra>"))
    fig.update_layout(hovermode="x unified", yaxis_title="Availability (%)")
    theme.show(theme.style_fig(fig, 320), key="trend")

    with st.expander("Failure event log & data export"):
        show = episodes.assign(cost_usd=episodes["cost_usd"].round(0),
                               downtime_hrs=episodes["downtime_hrs"].round(1))
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"cost_usd": st.column_config.NumberColumn("Cost ($)", format="$%d"),
                                    "start": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm"),
                                    "end": st.column_config.DatetimeColumn(format="DD MMM YYYY HH:mm")})
        c1, c2 = st.columns(2)
        c1.download_button("Download failure events (CSV)", data.to_csv_bytes(episodes),
                           "failure_events.csv", "text/csv", icon=":material/download:")
        c2.download_button("Download filtered fact_operations (CSV)", data.to_csv_bytes(ops),
                           "fact_operations_filtered.csv", "text/csv", icon=":material/download:")


def _wrap(label: str, width: int = 16) -> str:
    words, lines, cur = label.split(), [], ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return "<br>".join([*lines, cur])


def _pareto_fig(p: pd.DataFrame) -> go.Figure:
    p = p.assign(failure_name=p["failure_name"].map(_wrap))
    # Two stacked panels sharing x instead of a dual-axis chart.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    fig.add_trace(go.Bar(x=p["failure_name"], y=p["cost_usd"], marker_color=theme.BLUE, name="Downtime cost",
                         customdata=p[["hours", "cum_pct"]],
                         hovertemplate="<b>%{x}</b><br>Cost $%{y:,.0f}<br>%{customdata[0]} failed hours"
                                       "<br>Cumulative %{customdata[1]:.1f}%<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=p["failure_name"], y=p["cum_pct"], mode="lines+markers+text", name="Cumulative %",
                             line=dict(color=theme.ORANGE, width=2), marker=dict(size=8),
                             text=[f"{v:.0f}%" for v in p["cum_pct"]], textposition="top center",
                             textfont=dict(color=theme.INK_2, size=11),
                             hovertemplate="<b>%{x}</b><br>Cumulative %{y:.1f}%<extra></extra>"),
                  row=2, col=1)
    fig.add_hline(y=80, line=dict(color=theme.INK_2, width=1, dash="dot"), row=2, col=1,
                  annotation_text="80%", annotation_font_color=theme.INK_2, annotation_position="bottom right")
    fig.update_yaxes(title_text="Cost ($)", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Cum. %", range=[0, 135], ticksuffix="%", row=2, col=1)
    fig.update_layout(showlegend=False, margin=dict(b=70))
    fig.update_xaxes(tickangle=0, tickfont=dict(size=10))
    return theme.style_fig(fig, 420)


def _heatmap_fig(ops: pd.DataFrame) -> go.Figure:
    hm = (ops.assign(downtime_h=ops["downtime_mins"] / 60)
          .pivot_table(index="machine_id", columns="date_val", values="downtime_h", aggfunc="sum", fill_value=0))
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=hm.columns, y=hm.index, colorscale=theme.SEQ_DARK, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="h", font=dict(color=theme.INK_2)), tickfont=dict(color=theme.INK_2),
                      thickness=10),
        hovertemplate="<b>%{y}</b><br>%{x|%d %b %Y}<br>Downtime %{z:.1f} h<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return theme.style_fig(fig, 420)
