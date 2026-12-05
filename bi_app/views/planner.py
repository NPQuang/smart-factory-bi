"""Page 4 - Action & ROI Planner (Prescriptive: what should we do?).

F6  Maintenance queue: High/Critical machines ranked by risk, with a
    "Schedule inspection" button that writes to fact_maintenance_actions,
    and an action log where technicians update the work-order status.
F7  What-if ROI simulator: yearly cost of reactive vs. predictive maintenance.

Engineers see F6 (their plant only), Executives see F7, Admins see both.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_app import data, db, theme
from bi_app.config import ACTION_STATUSES, ML_METRICS_PATH, RISK_TIERS, SIGNATURE_START, load_json
from bi_app.context import ViewContext

HOURS_PER_YEAR = 8760


def render(ctx: ViewContext) -> None:
    """Draw the page. Show tabs only when the user can see both sections."""
    theme.page_header("Action & ROI Planner",
                      "Turn risk scores into scheduled work and quantify the business case.",
                      "Prescriptive · What should we do?")

    if ctx.can_schedule and ctx.can_simulate_roi:
        tab_queue, tab_roi = st.tabs(["F6 · Maintenance queue", "F7 · What-if ROI simulator"])
        with tab_queue:
            render_queue(ctx)
        with tab_roi:
            render_roi(ctx)
    elif ctx.can_schedule:
        render_queue(ctx)
    elif ctx.can_simulate_roi:
        render_roi(ctx)


# ============================================================ F6 - maintenance queue
def default_clock(ctx: ViewContext) -> datetime:
    """Start the clock 10 h before the documented air leak, if that date is in the data."""
    demo_time = SIGNATURE_START - timedelta(hours=10)
    if ctx.data_min <= demo_time.date() <= ctx.data_max:
        return demo_time
    return datetime.combine(ctx.data_max, time(23))


def peak_risk_per_machine(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each machine, the prediction row with the highest probability."""
    if preds.empty:
        return preds
    best_rows = preds.groupby("machine_id")["failure_probability"].idxmax()
    return preds.loc[best_rows]


def render_queue(ctx: ViewContext) -> None:
    """F6: pick a moment in time, list risky machines, schedule inspections."""
    theme.section("F6 · Prescriptive maintenance queue",
                  "Highest 12 h-ahead risk per machine inside the look-back window. "
                  "Move the simulation clock to replay any moment of the Gold history.")

    # 1. Controls: "simulation clock" (date + hour) and look-back window.
    start_clock = default_clock(ctx)
    col_date, col_hour, col_window = st.columns([1.2, 1.4, 1.4])
    clock_date = col_date.date_input("Simulation clock - date", value=start_clock.date(),
                                     min_value=ctx.data_min, max_value=ctx.data_max, key="q_date")
    clock_hour = col_hour.slider("Hour", 0, 23, start_clock.hour, key="q_hour", format="%02d:00")
    lookback_h = col_window.slider("Look-back window (h)", 1, 72,
                                   ctx.setting("queue_lookback_hours", int), key="q_lookback")
    clock = datetime.combine(clock_date, time(clock_hour))
    window_start = clock - timedelta(hours=lookback_h - 1)

    # 2. Data: peak risk per machine in the window, and the open work orders.
    preds = data.predictions(ctx.machine_ids, window_start, clock + timedelta(hours=1))
    peaks = peak_risk_per_machine(preds)
    min_tier = ctx.settings.get("queue_min_tier", "High")
    allowed_tiers = RISK_TIERS[RISK_TIERS.index(min_tier):]
    queue = peaks[peaks["risk_tier"].isin(allowed_tiers)] if not peaks.empty else peaks
    if not queue.empty:
        queue = queue.sort_values(["failure_probability", "estimated_loss_usd"], ascending=False)

    actions = data.maintenance_actions(ctx.machine_ids)
    open_actions = actions[actions["status"] != "Completed"]
    machines_with_open_order = set(open_actions["machine_id"])

    # 3. KPI tiles.
    critical_count = int((peaks["risk_tier"] == "Critical").sum()) if not peaks.empty else 0
    exposure = queue["estimated_loss_usd"].sum() if not queue.empty else 0
    theme.kpi_row([
        ("Machines in queue", f"{len(queue)}", f"of {len(ctx.machine_ids)} in scope · tier ≥ {min_tier}"),
        ("Critical", f"{critical_count}", "peak tier in window"),
        ("Exposure at risk", theme.fmt_money(exposure), "sum of estimated losses"),
        ("Open work orders", f"{len(open_actions)}", "Scheduled / In Progress"),
    ], accent=[None, theme.TIER_COLORS["Critical"], None, None])

    # 4. Queue table + "Schedule inspection" button.
    if queue.empty:
        st.success(f"No machine reaches {min_tier} risk between {window_start:%d %b %H:00} and "
                   f"{clock:%d %b %H:00}. Try the default clock (5 Jun 2020 00:00) to replay the air leak.")
    else:
        table = build_queue_table(queue, machines_with_open_order, ctx.setting("inspection_cost_usd"))
        selected = show_queue_editor(table, editor_key=f"queue_{clock:%Y%m%d%H}_{lookback_h}")
        render_schedule_button(ctx, selected, machines_with_open_order)

    render_action_log(ctx, actions)


def build_queue_table(queue: pd.DataFrame, open_order_ids: set, default_inspection_cost: float) -> pd.DataFrame:
    """Turn the ranked predictions into the table shown to the engineer."""
    queue = queue.reset_index(drop=True)
    # Use the failure catalog's preventive cost; fall back to the Admin default when it is 0.
    inspection_cost = queue["avg_preventive_cost"].where(queue["avg_preventive_cost"] > 0,
                                                         default_inspection_cost)
    table = pd.DataFrame({
        "Schedule": False,
        "Priority": np.arange(1, len(queue) + 1),
        "Machine": queue["machine_id"],
        "Plant": queue["plant_name"],
        "Risk tier": queue["risk_tier"].map(theme.tier_label),
        "P(failure 12h) %": (queue["failure_probability"] * 100).round(1),
        "Peak at": queue["full_ts"],
        "Predicted failure mode": queue["predicted_failure_mode"],
        "Recommended action": queue["recommended_action"],
        "Est. loss ($)": queue["estimated_loss_usd"].round(0),
        "Inspection ($)": inspection_cost,
        "Work order": queue["machine_id"].map(lambda mid: "Open" if mid in open_order_ids else "-"),
    })
    table["Net savings ($)"] = table["Est. loss ($)"] - table["Inspection ($)"]
    return table


def show_queue_editor(table: pd.DataFrame, editor_key: str) -> pd.DataFrame:
    """Show the queue with a checkbox column; return the rows the user ticked."""
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=editor_key,
        disabled=[col for col in table.columns if col != "Schedule"],
        column_config={
            "Schedule": st.column_config.CheckboxColumn("Select", help="Tick, then press Schedule inspection"),
            "P(failure 12h) %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "Peak at": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
            "Recommended action": st.column_config.TextColumn(width="large"),
            "Est. loss ($)": st.column_config.NumberColumn(format="$%,.0f"),
            "Inspection ($)": st.column_config.NumberColumn(format="$%,.0f"),
            "Net savings ($)": st.column_config.NumberColumn(format="$%,.0f"),
        },
    )
    return edited[edited["Schedule"]]


def render_schedule_button(ctx: ViewContext, selected: pd.DataFrame, open_order_ids: set) -> None:
    """Insert one 'Scheduled' work order per selected machine (skip machines already open)."""
    col_button, col_help = st.columns([1, 3])
    col_help.caption("Writes one row per selected machine to `fact_maintenance_actions` "
                     "(status *Scheduled*). Machines with an open work order are skipped.")
    clicked = col_button.button("Schedule inspection", type="primary", icon=":material/event_available:",
                                disabled=selected.empty, width="stretch")
    if not clicked:
        return

    to_insert = selected[~selected["Machine"].isin(open_order_ids)]
    skipped = sorted(set(selected["Machine"]) & open_order_ids)
    rows = [
        (row["Machine"], ctx.user["username"],
         f"[{row['Predicted failure mode']}] {row['Recommended action']}",
         "Scheduled", float(row["Inspection ($)"]))
        for _, row in to_insert.iterrows()
    ]
    if rows:
        db.execute_many(
            "INSERT INTO fact_maintenance_actions "
            "(machine_id, scheduled_by, recommended_action, status, estimated_cost_usd) "
            "VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
        data.clear_caches()
        st.toast(f"Scheduled {len(rows)} inspection(s) → fact_maintenance_actions", icon="✅")
    if skipped:
        st.toast(f"Skipped {', '.join(skipped)}: an open work order already exists.", icon="⚠️")
    st.rerun()


def render_action_log(ctx: ViewContext, actions: pd.DataFrame) -> None:
    """Work-order list where only the status column can be edited and saved."""
    theme.section("Maintenance action log", "Update the status as technicians progress.")
    if actions.empty:
        st.caption("No work orders yet for the machines in scope.")
        return

    edited = st.data_editor(
        actions, hide_index=True, width="stretch", key="action_log",
        disabled=[col for col in actions.columns if col != "status"],
        column_config={
            "action_id": st.column_config.NumberColumn("ID", format="%d"),
            "status": st.column_config.SelectboxColumn("Status", options=list(ACTION_STATUSES), required=True),
            "estimated_cost_usd": st.column_config.NumberColumn("Cost ($)", format="$%,.0f"),
            "created_at": st.column_config.DatetimeColumn("Created", format="DD MMM YYYY HH:mm"),
            "recommended_action": st.column_config.TextColumn("Action", width="large"),
        },
    )
    changed = edited[edited["status"] != actions["status"]]

    col_save, col_download = st.columns([1, 3])
    if col_save.button("Save status changes", disabled=changed.empty, icon=":material/save:", width="stretch"):
        # The machine_id filter stops a user from editing work orders outside their plant.
        db.execute_many(
            "UPDATE fact_maintenance_actions SET status = %s WHERE action_id = %s AND machine_id = ANY(%s)",
            [(row.status, int(row.action_id), list(ctx.machine_ids)) for row in changed.itertuples()],
        )
        data.clear_caches()
        st.toast(f"Updated {len(changed)} work order(s).", icon="✅")
        st.rerun()
    col_download.download_button("Download action log (CSV)", data.to_csv_bytes(actions),
                                 "maintenance_actions.csv", "text/csv", icon=":material/download:")


# ============================================================ F7 - ROI simulator
def history_baseline(ctx: ViewContext) -> dict:
    """Slider defaults computed from the full Gold history of the machines in scope."""
    ops = data.operations(ctx.machine_ids, ctx.data_min, ctx.data_max)
    episodes = data.failure_episodes(ops)
    machine_years = max(len(ops) / HOURS_PER_YEAR, 1e-9)  # one row = one machine-hour

    catalog = data.failure_types()
    seen_modes = catalog[catalog["failure_name"].isin(episodes["failure_name"])]

    has_failures = len(episodes) > 0
    return {
        "failures_per_year": len(episodes) / machine_years if has_failures else 4.0,
        "downtime_hours": float(episodes["downtime_hrs"].mean()) if has_failures else 8.0,
        "repair_cost": float(seen_modes["avg_repair_cost"].mean()) if len(seen_modes) else 3200.0,
        "downtime_cost_per_hour": float(ctx.machines["downtime_cost_per_hr"].mean()),
        "event_count": len(episodes),
        "machine_hours": len(ops),
    }


def roi_inputs(ctx: ViewContext, base: dict) -> dict:
    """Draw the sliders and return the chosen values."""
    metrics = load_json(ML_METRICS_PATH) or {}
    return {
        "inspection_cost": st.slider("Preventive inspection cost ($)", 100, 3000,
                                     int(ctx.setting("inspection_cost_usd")), 50),
        "downtime_cost_per_hour": st.slider("Unplanned downtime cost ($/h)", 500, 15000,
                                            int(round(base["downtime_cost_per_hour"], -2)), 100),
        "downtime_hours": st.slider("Downtime per unplanned failure (h)", 1.0, 72.0,
                                    float(np.clip(round(base["downtime_hours"], 1), 1, 72)), 0.5),
        "repair_cost": st.slider("Corrective repair cost per failure ($)", 0, 10000,
                                 int(round(base["repair_cost"], -2)), 100),
        "failures_per_year": st.slider("Failures per machine per year", 0.5, 40.0,
                                       float(np.clip(round(base["failures_per_year"], 1), 0.5, 40)), 0.5),
        "recall": st.slider("Model recall (failures caught)", 0.0, 1.0,
                            float(metrics.get("positive_recall", 0.64)), 0.01),
        "false_alarms_per_year": st.slider("False-alarm inspections per machine per year", 0, 60, 12),
        "fleet_size": st.slider("Fleet size (machines)", 1, 200, max(len(ctx.machine_ids), 1)),
    }


def yearly_costs(p: dict, recall: float) -> tuple[dict, dict]:
    """Yearly cost per component for reactive and predictive maintenance.

    Simple model: a caught failure costs one planned inspection instead of
    downtime + repair, a missed failure costs the full amount, and every
    false alarm costs one inspection.
    """
    failures = p["fleet_size"] * p["failures_per_year"]
    downtime_per_failure = p["downtime_hours"] * p["downtime_cost_per_hour"]
    reactive = {
        "Downtime loss": failures * downtime_per_failure,
        "Corrective repair": failures * p["repair_cost"],
        "Planned inspections": 0.0,
        "False-alarm inspections": 0.0,
    }
    predictive = {
        "Downtime loss": failures * (1 - recall) * downtime_per_failure,
        "Corrective repair": failures * (1 - recall) * p["repair_cost"],
        "Planned inspections": failures * recall * p["inspection_cost"],
        "False-alarm inspections": p["fleet_size"] * p["false_alarms_per_year"] * p["inspection_cost"],
    }
    return reactive, predictive


def yearly_savings(p: dict, recall: float) -> float:
    """Reactive cost minus predictive cost for a given recall."""
    reactive, predictive = yearly_costs(p, recall)
    return sum(reactive.values()) - sum(predictive.values())


def break_even_recall(p: dict) -> float:
    """Recall at which savings are exactly zero (NaN if never reached)."""
    failure_cost = p["downtime_hours"] * p["downtime_cost_per_hour"] + p["repair_cost"]
    gain_per_recall = p["failures_per_year"] * (failure_cost - p["inspection_cost"])
    if gain_per_recall <= 0:
        return float("nan")
    return p["false_alarms_per_year"] * p["inspection_cost"] / gain_per_recall


def render_roi(ctx: ViewContext) -> None:
    """F7: sliders on the left, KPIs and charts on the right."""
    theme.section("F7 · What-if ROI simulator",
                  "Defaults come from the Gold history and the M3 model metrics. "
                  "Move the sliders to stress-test the business case for predictive maintenance.")
    base = history_baseline(ctx)

    col_inputs, col_output = st.columns([1, 2.1])
    with col_inputs, st.container(border=True):
        params = roi_inputs(ctx, base)
        st.caption(f"History: {base['event_count']} failure events over {base['machine_hours']:,} machine-hours.")

    recall = params["recall"]
    reactive, predictive = yearly_costs(params, recall)
    reactive_total = sum(reactive.values())
    savings = yearly_savings(params, recall)
    inspection_spend = predictive["Planned inspections"] + predictive["False-alarm inspections"]
    failure_cost = params["downtime_hours"] * params["downtime_cost_per_hour"] + params["repair_cost"]
    breakeven = break_even_recall(params)

    savings_note = f"{savings / reactive_total * 100:.1f}% of reactive cost" if reactive_total else "-"
    roi_value = f"{savings / inspection_spend * 100:,.0f}%" if inspection_spend else "-"
    breakeven_value = f"{breakeven * 100:.1f}%" if np.isfinite(breakeven) else "n/a"

    with col_output:
        theme.kpi_row([
            ("Annual savings", theme.fmt_money(savings), savings_note),
            ("ROI", roi_value, "savings ÷ inspection spend"),
            ("Cost per failure", theme.fmt_money(failure_cost), f"vs. ${params['inspection_cost']:,} inspection"),
            ("Break-even recall", breakeven_value, "model must catch at least this share"),
        ])
        theme.show(cost_stack_fig(reactive, predictive), key="roi_stack")
        theme.show(sensitivity_fig(params, breakeven), key="roi_sens")
        st.caption("Model: caught failures cost one planned inspection instead of downtime + repair; "
                   "missed failures cost the full unplanned amount; each false alarm costs one inspection.")


def cost_stack_fig(reactive: dict, predictive: dict) -> go.Figure:
    """Two stacked horizontal bars: reactive vs. predictive yearly cost."""
    scenarios = ["Reactive", "Predictive (ML)"]
    fig = go.Figure()
    for i, component in enumerate(reactive):
        fig.add_trace(go.Bar(
            y=scenarios, x=[reactive[component], predictive[component]], name=component, orientation="h",
            marker=dict(color=theme.SERIES[i], line=dict(width=2, color=theme.SURFACE)),
            hovertemplate=f"<b>%{{y}}</b><br>{component}: $%{{x:,.0f}}<extra></extra>",
        ))
    # Total label at the end of each bar.
    for scenario, total in zip(scenarios, [sum(reactive.values()), sum(predictive.values())]):
        fig.add_annotation(x=total, y=scenario, text=f"  {theme.fmt_money(total)}", showarrow=False,
                           xanchor="left", font=dict(color=theme.INK, size=12))
    fig.update_layout(barmode="stack", xaxis_title="Annual cost ($)", xaxis_tickprefix="$",
                      title="Annual maintenance cost by component",
                      margin=dict(l=110, r=70, t=40, b=90),
                      legend=dict(orientation="h", yanchor="top", y=-0.32, x=0, traceorder="normal"))
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return theme.style_fig(fig, 320)


def sensitivity_fig(params: dict, breakeven: float) -> go.Figure:
    """Line of yearly savings for every recall from 0 % to 100 %."""
    recalls = np.linspace(0, 1, 101)
    savings = [yearly_savings(params, r) for r in recalls]
    current = params["recall"]

    fig = go.Figure(go.Scatter(x=recalls, y=savings, mode="lines", line=dict(color=theme.BLUE, width=2),
                               hovertemplate="Recall %{x:.0%}<br>Savings $%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[current], y=[yearly_savings(params, current)], mode="markers+text",
                             marker=dict(size=11, color=theme.ORANGE, line=dict(width=2, color=theme.SURFACE)),
                             text=["current model"], textposition="top left",
                             textfont=dict(color=theme.INK_2), hoverinfo="skip"))
    fig.add_hline(y=0, line=dict(color=theme.AXIS, width=1))
    if np.isfinite(breakeven) and 0 <= breakeven <= 1:
        fig.add_vline(x=breakeven, line=dict(color=theme.INK_2, width=1, dash="dot"),
                      annotation_text=f"break-even {breakeven:.0%}", annotation_font_color=theme.INK_2)
    fig.update_layout(showlegend=False, xaxis_title="Model recall", yaxis_title="Annual savings ($)",
                      xaxis_tickformat=".0%", yaxis_tickprefix="$", title="Savings sensitivity to model recall")
    return theme.style_fig(fig, 300)
