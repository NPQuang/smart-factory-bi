"""Page 4 — Action & ROI Planner (Prescriptive: what should we do?).

F6  Prescriptive maintenance queue: priority-ranked High/Critical machines with the
    recommended technician action and a working "Schedule inspection" button that
    writes to fact_maintenance_actions (+ editable action log / status workflow).
F7  What-if ROI simulator: reactive vs. predictive maintenance annual cost.

Role gating: Engineers get F6 (scoped to their plant), Executives get F7, Admins both.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_app import data, db, theme
from bi_app.config import (ACTION_STATUSES, ML_METRICS_PATH, RISK_TIERS, SIGNATURE_START,
                           load_json)
from bi_app.context import ViewContext


def render(ctx: ViewContext) -> None:
    theme.page_header("Action & ROI Planner",
                      "Turn risk scores into scheduled work and quantify the business case.",
                      "Prescriptive · What should we do?")
    sections = []
    if ctx.can_schedule:
        sections.append("F6 · Maintenance queue")
    if ctx.can_simulate_roi:
        sections.append("F7 · What-if ROI simulator")

    if len(sections) == 2:
        tab_q, tab_r = st.tabs(sections)
        with tab_q:
            _queue(ctx)
        with tab_r:
            _roi(ctx)
    elif ctx.can_schedule:
        _queue(ctx)
    elif ctx.can_simulate_roi:
        _roi(ctx)


# ====================================================================== F6
def _default_as_of(ctx: ViewContext) -> datetime:
    sig = SIGNATURE_START - timedelta(hours=10)  # 10 h before the documented air leak
    if ctx.data_min <= sig.date() <= ctx.data_max:
        return sig
    return datetime.combine(ctx.data_max, time(23))


def _queue(ctx: ViewContext) -> None:
    theme.section("F6 · Prescriptive maintenance queue",
                  "Peak 12 h-ahead risk per machine inside the look-back window, ranked by probability then loss. "
                  "Move the simulation clock to replay any moment of the Gold history.")
    default = _default_as_of(ctx)
    c1, c2, c3 = st.columns([1.2, 1.4, 1.4])
    d = c1.date_input("Simulation clock — date", value=default.date(), min_value=ctx.data_min,
                      max_value=ctx.data_max, key="q_date")
    h = c2.slider("Hour", 0, 23, default.hour, key="q_hour", format="%02d:00")
    lookback = c3.slider("Look-back window (h)", 1, 72, ctx.setting("queue_lookback_hours", int), key="q_lookback")
    as_of = datetime.combine(d, time(h))

    preds = data.predictions(ctx.machine_ids, as_of - timedelta(hours=lookback - 1), as_of + timedelta(hours=1))
    min_tier = ctx.settings.get("queue_min_tier", "High")
    allowed = RISK_TIERS[RISK_TIERS.index(min_tier):] if min_tier in RISK_TIERS else ("High", "Critical")

    actions = data.maintenance_actions(ctx.machine_ids)
    open_actions = actions[actions["status"] != "Completed"] if not actions.empty else actions
    open_ids = set(open_actions["machine_id"]) if not open_actions.empty else set()

    if preds.empty:
        st.info("No predictions in this window.")
        queue = pd.DataFrame()
    else:
        peak = preds.loc[preds.groupby("machine_id")["failure_probability"].idxmax()]
        queue = (peak[peak["risk_tier"].isin(allowed)]
                 .sort_values(["failure_probability", "estimated_loss_usd"], ascending=False)
                 .reset_index(drop=True))

    tiers_all = (preds.loc[preds.groupby("machine_id")["failure_probability"].idxmax(), "risk_tier"]
                 .value_counts() if not preds.empty else pd.Series(dtype=int))
    theme.kpi_row([
        ("Machines in queue", f"{len(queue)}", f"of {len(ctx.machine_ids)} in scope · tier ≥ {min_tier}"),
        ("Critical", f"{int(tiers_all.get('Critical', 0))}", "peak tier in window"),
        ("Exposure at risk", theme.fmt_money(queue["estimated_loss_usd"].sum() if not queue.empty else 0),
         "sum of estimated losses"),
        ("Open work orders", f"{len(open_actions)}", "Scheduled / In Progress"),
    ], accent=[None, theme.TIER_COLORS["Critical"], None, None])

    if queue.empty:
        st.success(f"No machine reaches {min_tier} risk between {as_of - timedelta(hours=lookback - 1):%d %b %H:00} "
                   f"and {as_of:%d %b %H:00}. Try the default clock (5 Jun 2020 00:00) to replay the air leak.")
    else:
        inspection_default = ctx.setting("inspection_cost_usd")
        view = pd.DataFrame({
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
            "Inspection ($)": queue["avg_preventive_cost"].where(queue["avg_preventive_cost"] > 0,
                                                                 inspection_default),
            "Work order": queue["machine_id"].map(lambda m: "Open" if m in open_ids else "—"),
        })
        view["Net savings ($)"] = view["Est. loss ($)"] - view["Inspection ($)"]
        edited = st.data_editor(
            view, hide_index=True, width="stretch", key=f"queue_editor_{as_of:%Y%m%d%H}_{lookback}",
            disabled=[c for c in view.columns if c != "Schedule"],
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
        picked = edited[edited["Schedule"]]
        b1, b2 = st.columns([1, 3])
        if b1.button("Schedule inspection", type="primary", icon=":material/event_available:",
                     disabled=picked.empty, width="stretch"):
            rows = [(r["Machine"], ctx.user["username"],
                     f"[{r['Predicted failure mode']}] {r['Recommended action']}", "Scheduled",
                     float(r["Inspection ($)"]))
                    for _, r in picked.iterrows() if r["Machine"] not in open_ids]
            skipped = sorted(set(picked["Machine"]) & open_ids)
            if rows:
                db.execute_many(
                    "INSERT INTO fact_maintenance_actions "
                    "(machine_id, scheduled_by, recommended_action, status, estimated_cost_usd) "
                    "VALUES (%s, %s, %s, %s, %s)", rows)
                data.clear_caches()
                st.toast(f"Scheduled {len(rows)} inspection(s) → fact_maintenance_actions", icon="✅")
            if skipped:
                st.toast(f"Skipped {', '.join(skipped)}: an open work order already exists.", icon="⚠️")
            st.rerun()
        b2.caption("Writes one row per selected machine to `fact_maintenance_actions` (status *Scheduled*). "
                   "Machines with an open work order are skipped.")

    _action_log(ctx, actions)


def _action_log(ctx: ViewContext, actions: pd.DataFrame) -> None:
    theme.section("Maintenance action log", "Work-order write-back. Update the status as technicians progress.")
    if actions.empty:
        st.caption("No work orders yet for the machines in scope.")
        return
    edited = st.data_editor(
        actions, hide_index=True, width="stretch", key="action_log",
        disabled=[c for c in actions.columns if c != "status"],
        column_config={
            "action_id": st.column_config.NumberColumn("ID", format="%d"),
            "status": st.column_config.SelectboxColumn("Status", options=list(ACTION_STATUSES), required=True),
            "estimated_cost_usd": st.column_config.NumberColumn("Cost ($)", format="$%,.0f"),
            "created_at": st.column_config.DatetimeColumn("Created", format="DD MMM YYYY HH:mm"),
            "recommended_action": st.column_config.TextColumn("Action", width="large"),
        },
    )
    changed = edited[edited["status"] != actions["status"]]
    c1, c2 = st.columns([1, 3])
    if c1.button("Save status changes", disabled=changed.empty, icon=":material/save:", width="stretch"):
        db.execute_many(
            "UPDATE fact_maintenance_actions SET status = %s WHERE action_id = %s AND machine_id = ANY(%s)",
            [(r.status, int(r.action_id), list(ctx.machine_ids)) for r in changed.itertuples()])
        data.clear_caches()
        st.toast(f"Updated {len(changed)} work order(s).", icon="✅")
        st.rerun()
    c2.download_button("Download action log (CSV)", data.to_csv_bytes(actions), "maintenance_actions.csv",
                       "text/csv", icon=":material/download:")


# ====================================================================== F7
def _baseline(ctx: ViewContext) -> dict:
    ops = data.operations(ctx.machine_ids, ctx.data_min, ctx.data_max)
    eps = data.failure_episodes(ops)
    machine_years = max(len(ops) / 8760, 1e-9)
    ft = data.failure_types()
    seen = ft[ft["failure_name"].isin(eps["failure_name"])]
    return {
        "failures_per_machine_year": len(eps) / machine_years if len(eps) else 4.0,
        "downtime_h_per_failure": float(eps["downtime_hrs"].mean()) if len(eps) else 8.0,
        "repair_cost": float(seen["avg_repair_cost"].mean()) if len(seen) else 3200.0,
        "cost_per_hr": float(ctx.machines["downtime_cost_per_hr"].mean()),
        "events": len(eps), "machine_hours": len(ops),
    }


def _roi(ctx: ViewContext) -> None:
    theme.section("F7 · What-if ROI simulator",
                  "Defaults are derived from the Gold history and the M3 model metrics — move the sliders to stress-test "
                  "the business case for predictive maintenance.")
    base = _baseline(ctx)
    metrics = load_json(ML_METRICS_PATH) or {}

    ctrl, out = st.columns([1, 2.1])
    with ctrl, st.container(border=True):
        insp = st.slider("Preventive inspection cost ($)", 100, 3000, int(ctx.setting("inspection_cost_usd")), 50)
        cph = st.slider("Unplanned downtime cost ($/h)", 500, 15000, int(round(base["cost_per_hr"], -2)), 100)
        dh = st.slider("Downtime per unplanned failure (h)", 1.0, 72.0,
                       float(np.clip(round(base["downtime_h_per_failure"], 1), 1, 72)), 0.5)
        repair = st.slider("Corrective repair cost per failure ($)", 0, 10000, int(round(base["repair_cost"], -2)), 100)
        fpy = st.slider("Failures per machine per year", 0.5, 40.0,
                        float(np.clip(round(base["failures_per_machine_year"], 1), 0.5, 40)), 0.5)
        recall = st.slider("Model recall (failures caught)", 0.0, 1.0, float(metrics.get("positive_recall", 0.64)),
                           0.01)
        fa = st.slider("False-alarm inspections per machine per year", 0, 60, 12)
        fleet = st.slider("Fleet size (machines)", 1, 200, max(len(ctx.machine_ids), 1))
        st.caption(f"History: {base['events']} failure events over {base['machine_hours']:,} machine-hours.")

    unplanned = dh * cph + repair
    reactive = {"Downtime loss": fleet * fpy * dh * cph, "Corrective repair": fleet * fpy * repair,
                "Planned inspections": 0.0, "False-alarm inspections": 0.0}
    predictive = {"Downtime loss": fleet * fpy * (1 - recall) * dh * cph,
                  "Corrective repair": fleet * fpy * (1 - recall) * repair,
                  "Planned inspections": fleet * fpy * recall * insp,
                  "False-alarm inspections": fleet * fa * insp}
    r_total, p_total = sum(reactive.values()), sum(predictive.values())
    savings = r_total - p_total
    spend = predictive["Planned inspections"] + predictive["False-alarm inspections"]
    margin = fpy * (unplanned - insp)
    breakeven = (fa * insp / margin) if margin > 0 else float("nan")

    with out:
        theme.kpi_row([
            ("Annual savings", theme.fmt_money(savings), f"{savings / r_total * 100:.1f}% of reactive cost"
             if r_total else "—"),
            ("ROI", f"{savings / spend * 100:,.0f}%" if spend else "—", "savings ÷ inspection spend"),
            ("Cost per failure", theme.fmt_money(unplanned), f"vs. ${insp:,} inspection"),
            ("Break-even recall", f"{breakeven * 100:.1f}%" if np.isfinite(breakeven) else "n/a",
             "model must catch at least this share"),
        ])
        theme.show(_cost_stack_fig(reactive, predictive), key="roi_stack")
        theme.show(_sensitivity_fig(fleet, fpy, unplanned, insp, fa, recall, breakeven), key="roi_sens")
        st.caption("Model: caught failures cost one planned inspection instead of downtime + repair; missed failures "
                   "cost the full unplanned amount; each false alarm costs one inspection.")


def _cost_stack_fig(reactive: dict, predictive: dict) -> go.Figure:
    fig = go.Figure()
    for i, comp in enumerate(reactive):
        vals = [reactive[comp], predictive[comp]]
        fig.add_trace(go.Bar(y=["Reactive", "Predictive (ML)"], x=vals, name=comp, orientation="h",
                             marker=dict(color=theme.SERIES[i], line=dict(width=2, color=theme.SURFACE)),
                             hovertemplate=f"<b>%{{y}}</b><br>{comp}: $%{{x:,.0f}}<extra></extra>"))
    totals = [sum(reactive.values()), sum(predictive.values())]
    for y, t in zip(["Reactive", "Predictive (ML)"], totals):
        fig.add_annotation(x=t, y=y, text=f"  {theme.fmt_money(t)}", showarrow=False, xanchor="left",
                           font=dict(color=theme.INK, size=12))
    fig.update_layout(barmode="stack", xaxis_title="Annual cost ($)", xaxis_tickprefix="$",
                      margin=dict(l=110, r=70, t=40, b=90), title="Annual maintenance cost by component",
                      legend=dict(orientation="h", yanchor="top", y=-0.32, x=0, traceorder="normal"))
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return theme.style_fig(fig, 320)


def _sensitivity_fig(fleet, fpy, unplanned, insp, fa, recall, breakeven) -> go.Figure:
    r = np.linspace(0, 1, 101)
    s = fleet * (fpy * r * (unplanned - insp) - fa * insp)
    fig = go.Figure(go.Scatter(x=r, y=s, mode="lines", line=dict(color=theme.BLUE, width=2), name="Savings",
                               hovertemplate="Recall %{x:.0%}<br>Savings $%{y:,.0f}<extra></extra>"))
    cur = fleet * (fpy * recall * (unplanned - insp) - fa * insp)
    fig.add_trace(go.Scatter(x=[recall], y=[cur], mode="markers+text", marker=dict(size=11, color=theme.ORANGE,
                             line=dict(width=2, color=theme.SURFACE)), text=["current model"],
                             textposition="top left", textfont=dict(color=theme.INK_2), hoverinfo="skip"))
    fig.add_hline(y=0, line=dict(color=theme.AXIS, width=1))
    if np.isfinite(breakeven) and 0 <= breakeven <= 1:
        fig.add_vline(x=breakeven, line=dict(color=theme.INK_2, width=1, dash="dot"),
                      annotation_text=f"break-even {breakeven:.0%}", annotation_font_color=theme.INK_2)
    fig.update_layout(showlegend=False, xaxis_title="Model recall", yaxis_title="Annual savings ($)",
                      xaxis_tickformat=".0%", yaxis_tickprefix="$", title="Savings sensitivity to model recall")
    return theme.style_fig(fig, 300)
