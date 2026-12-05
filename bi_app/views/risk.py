"""Page 3 — ML Risk Monitor (Predictive: what will happen?).

F5  Predictive risk matrix (failure probability vs. estimated loss, coloured by
    risk tier, sized by anomaly count) + top feature importances of the Spark
    MLlib winner (benchmarks/ml_evaluation_metrics.json).
+   Early-warning timeline with lead-time-to-failure table and model comparison.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_app import data, theme
from bi_app.config import ML_METRICS_PATH, RISK_TIERS, SIGNATURE_MACHINE, load_json
from bi_app.context import ViewContext


def render(ctx: ViewContext) -> None:
    theme.page_header("ML Risk Monitor",
                      "Spark MLlib 12-hour-ahead failure risk scores from fact_predictions.",
                      "Predictive · What will happen?")
    metrics = load_json(ML_METRICS_PATH) or {}
    threshold = ctx.setting("alert_threshold")

    preds = data.predictions_for_dates(ctx.machine_ids, ctx.start, ctx.end)
    if preds.empty:
        st.info("No predictions in the selected window. Run spark_jobs/03_ml_predictive_maintenance.py.")
        return
    preds = preds[preds["shift_name"].isin(ctx.shifts)]

    if metrics:
        cm = metrics.get("confusion_matrix", {})
        theme.kpi_row([
            ("Production model", metrics.get("model", "—").replace("SparkML_", ""),
             f"{metrics.get('test_rows', 0):,} test hours"),
            ("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}", "ranking quality"),
            ("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}", "imbalanced-class quality"),
            ("Recall (failure class)", f"{metrics.get('positive_recall', 0) * 100:.1f}%",
             f"TP {cm.get('tp', '—')} · FN {cm.get('fn', '—')}"),
            ("False-positive rate", f"{metrics.get('false_positive_rate', 0) * 100:.2f}%",
             f"alert threshold {threshold:.3f}"),
        ])

    # ---------------------------------------------------------- F5 risk matrix
    left, right = st.columns([1.55, 1])
    with left:
        theme.section("F5 · Predictive risk matrix",
                      "Each bubble = one machine-hour. Top-right = likely AND expensive → act first.")
        tiers = st.pills("Risk tiers", RISK_TIERS, selection_mode="multi", default=list(RISK_TIERS),
                         key="risk_tiers", format_func=theme.tier_label)
        theme.show(_matrix_fig(preds[preds["risk_tier"].isin(tiers or RISK_TIERS)], threshold), key="matrix")
    with right:
        theme.section("Top feature importances", f"{metrics.get('model', 'model')} · what drives the risk score")
        feats = pd.DataFrame(metrics.get("top_features", []))
        if feats.empty:
            st.info("benchmarks/ml_evaluation_metrics.json has no top_features.")
        else:
            theme.show(_importance_fig(feats), key="importance")

    # ---------------------------------------------------------- early warning
    theme.section("Early-warning timeline",
                  "Probability vs. alert threshold; red bands are actual failures. "
                  "Lead time = hours between the first alert and failure onset.")
    ids = list(ctx.machine_ids)
    machine = st.selectbox("Machine", ids, index=ids.index(SIGNATURE_MACHINE) if SIGNATURE_MACHINE in ids else 0,
                           key="risk_machine")
    ops = data.operations(ctx.machine_ids, ctx.start, ctx.end)
    episodes = data.failure_episodes(ops)
    theme.show(_timeline_fig(preds[preds["machine_id"] == machine],
                             episodes[episodes["machine_id"] == machine], threshold), key="timeline")

    leads = data.lead_times(preds, episodes, threshold)
    if not leads.empty:
        detected = leads["detected"].mean() * 100
        med = leads.loc[leads["detected"], "lead_time_h"].median()
        n_det, n_all = int(leads["detected"].sum()), len(leads)
        st.markdown(f"**{n_det} of {n_all}** failure events ({detected:.0f}%) were flagged before onset"
                    + (f" · median lead time **{med:.0f} h**" if pd.notna(med) else ""))
        st.dataframe(leads, hide_index=True, width="stretch", column_config={
            "failure_start": st.column_config.DatetimeColumn("Failure onset", format="DD MMM YYYY HH:mm"),
            "first_alert": st.column_config.DatetimeColumn("First alert", format="DD MMM YYYY HH:mm"),
            "lead_time_h": st.column_config.NumberColumn("Lead time (h)", format="%.0f"),
            "detected": st.column_config.CheckboxColumn("Flagged early"),
            "peak_probability": st.column_config.ProgressColumn("Peak prob. (48 h before)", min_value=0, max_value=1,
                                                                format="%.2f"),
        })

    with st.expander("Model comparison (Spark MLlib candidates)"):
        comp = pd.DataFrame(metrics.get("model_comparison", []))
        if not comp.empty:
            cols = ["model", "alert_threshold", "roc_auc", "pr_auc", "positive_precision", "positive_recall",
                    "positive_f2", "false_positive_rate"]
            st.dataframe(comp[[c for c in cols if c in comp]], hide_index=True, width="stretch")
        st.download_button("Download scored predictions (CSV)", data.to_csv_bytes(preds),
                           "fact_predictions_filtered.csv", "text/csv", icon=":material/download:")


def _matrix_fig(p: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    amax = max(float(p["anomaly_count"].max()) if not p.empty else 1.0, 1.0)
    for tier in RISK_TIERS:
        d = p[p["risk_tier"] == tier]
        if d.empty:
            continue
        fig.add_trace(go.Scattergl(
            x=d["estimated_loss_usd"], y=d["failure_probability"], mode="markers",
            name=f"{theme.tier_label(tier)} ({len(d):,})",
            marker=dict(color=theme.TIER_COLORS[tier], size=8 + 22 * d["anomaly_count"] / amax,
                        opacity=0.75 if tier in ("High", "Critical") else 0.45,
                        line=dict(width=1, color=theme.SURFACE)),
            customdata=d[["machine_id", "full_ts", "anomaly_count", "predicted_failure_mode"]],
            hovertemplate=("<b>%{customdata[0]}</b> · " + tier + "<br>%{customdata[1]|%d %b %Y %H:00}"
                           "<br>P(failure 12h) %{y:.1%}<br>Est. loss $%{x:,.0f}"
                           "<br>Anomalies %{customdata[2]}<br>%{customdata[3]}<extra></extra>"),
        ))
    fig.add_hline(y=threshold, line=dict(color=theme.INK_2, width=1, dash="dot"),
                  annotation_text=f"alert threshold {threshold:.2f}", annotation_font_color=theme.INK_2,
                  annotation_position="bottom right")
    fig.update_layout(xaxis_title="Estimated financial loss ($)", yaxis_title="Failure probability (next 12 h)",
                      xaxis_tickprefix="$", yaxis_tickformat=".0%", yaxis_range=[-0.03, 1.03])
    return theme.style_fig(fig, 460)


def _importance_fig(f: pd.DataFrame) -> go.Figure:
    f = f.sort_values("importance")
    fig = go.Figure(go.Bar(x=f["importance"], y=f["feature"], orientation="h", marker_color=theme.BLUE,
                           text=[f"{v:.3f}" for v in f["importance"]], textposition="outside",
                           textfont=dict(color=theme.INK_2, size=11), cliponaxis=False,
                           hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>"))
    fig.update_layout(xaxis_title="Relative importance", margin=dict(l=150, r=40))
    fig.update_yaxes(showgrid=False)
    return theme.style_fig(fig, 520)


def _timeline_fig(p: pd.DataFrame, episodes: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    for ep in episodes.itertuples(index=False):
        fig.add_vrect(x0=ep.start, x1=ep.end, fillcolor=theme.STATUS["critical"], opacity=0.16, line_width=0,
                      layer="below")
    fig.add_trace(go.Scatter(x=p["full_ts"], y=p["failure_probability"], mode="lines", name="P(failure 12h)",
                             line=dict(color=theme.BLUE, width=2),
                             customdata=p[["risk_tier"]],
                             hovertemplate="%{x|%d %b %Y %H:00}<br>P %{y:.1%} · %{customdata[0]}<extra></extra>"))
    alerts = p[p["failure_probability"] >= threshold]
    if not alerts.empty:
        fig.add_trace(go.Scatter(x=alerts["full_ts"], y=alerts["failure_probability"], mode="markers",
                                 name="Alert", marker=dict(color=theme.STATUS["serious"], size=8,
                                                           line=dict(width=2, color=theme.SURFACE)),
                                 hoverinfo="skip"))
    fig.add_hline(y=threshold, line=dict(color=theme.INK_2, width=1, dash="dot"),
                  annotation_text=f"threshold {threshold:.2f}", annotation_font_color=theme.INK_2)
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.02], yaxis_title="Failure probability",
                      hovermode="x unified",
                      xaxis=dict(rangeslider=dict(visible=True, bgcolor="#202020", thickness=0.08)))
    return theme.style_fig(fig, 380)
