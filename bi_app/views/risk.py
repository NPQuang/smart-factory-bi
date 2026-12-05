"""Page 3 - ML Risk Monitor (Predictive: what will happen?).

F5  Risk matrix: failure probability vs. estimated loss, coloured by risk tier and
    sized by anomaly count, next to the top feature importances of the Spark MLlib
    model (benchmarks/ml_evaluation_metrics.json).
+   Early-warning timeline and a table of how many hours before each failure the
    first alert fired, plus the model comparison table.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bi_app import data, theme
from bi_app.config import ML_METRICS_PATH, RISK_TIERS, SIGNATURE_MACHINE, load_json
from bi_app.context import ViewContext

COMPARISON_COLUMNS = ["model", "alert_threshold", "roc_auc", "pr_auc", "positive_precision",
                      "positive_recall", "positive_f2", "false_positive_rate"]


def render(ctx: ViewContext) -> None:
    """Draw the page for the current filter selection."""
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
        render_model_kpis(metrics, threshold)

    # F5 - risk matrix and feature importances
    col_matrix, col_features = st.columns([1.55, 1])
    with col_matrix:
        theme.section("F5 · Predictive risk matrix",
                      "Each bubble = one machine-hour. Top-right = likely AND expensive → act first.")
        tiers = st.pills("Risk tiers", RISK_TIERS, selection_mode="multi", default=list(RISK_TIERS),
                         key="risk_tiers", format_func=theme.tier_label)
        shown = preds[preds["risk_tier"].isin(tiers or RISK_TIERS)]
        theme.show(risk_matrix_fig(shown, threshold), key="matrix")
    with col_features:
        theme.section("Top feature importances", f"{metrics.get('model', 'model')} · what drives the risk score")
        features = pd.DataFrame(metrics.get("top_features", []))
        if features.empty:
            st.info("benchmarks/ml_evaluation_metrics.json has no top_features.")
        else:
            theme.show(importance_fig(features), key="importance")

    render_early_warning(ctx, preds, threshold)

    with st.expander("Model comparison (Spark MLlib candidates)"):
        comparison = pd.DataFrame(metrics.get("model_comparison", []))
        if not comparison.empty:
            columns = [col for col in COMPARISON_COLUMNS if col in comparison]
            st.dataframe(comparison[columns], hide_index=True, width="stretch")
        st.download_button("Download scored predictions (CSV)", data.to_csv_bytes(preds),
                           "fact_predictions_filtered.csv", "text/csv", icon=":material/download:")


def render_model_kpis(metrics: dict, threshold: float) -> None:
    """KPI tiles with the quality numbers of the production model."""
    confusion = metrics.get("confusion_matrix", {})
    theme.kpi_row([
        ("Production model", metrics.get("model", "-").replace("SparkML_", ""),
         f"{metrics.get('test_rows', 0):,} test hours"),
        ("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}", "ranking quality"),
        ("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}", "imbalanced-class quality"),
        ("Recall (failure class)", f"{metrics.get('positive_recall', 0) * 100:.1f}%",
         f"TP {confusion.get('tp', '-')} · FN {confusion.get('fn', '-')}"),
        ("False-positive rate", f"{metrics.get('false_positive_rate', 0) * 100:.2f}%",
         f"alert threshold {threshold:.3f}"),
    ])


def render_early_warning(ctx: ViewContext, preds: pd.DataFrame, threshold: float) -> None:
    """Timeline for one machine, then the lead-time table for every failure event."""
    theme.section("Early-warning timeline",
                  "Probability vs. alert threshold; red bands are real failures. "
                  "Lead time = hours between the first alert and the failure onset.")
    machine_ids = list(ctx.machine_ids)
    default_machine = machine_ids.index(SIGNATURE_MACHINE) if SIGNATURE_MACHINE in machine_ids else 0
    machine = st.selectbox("Machine", machine_ids, index=default_machine, key="risk_machine")

    episodes = data.failure_episodes(data.operations(ctx.machine_ids, ctx.start, ctx.end))
    theme.show(timeline_fig(preds[preds["machine_id"] == machine],
                            episodes[episodes["machine_id"] == machine], threshold), key="timeline")

    leads = data.lead_times(preds, episodes, threshold)
    if leads.empty:
        return
    flagged = int(leads["detected"].sum())
    median_lead = leads.loc[leads["detected"], "lead_time_h"].median()
    summary = f"**{flagged} of {len(leads)}** failure events ({flagged / len(leads):.0%}) were flagged before onset"
    if pd.notna(median_lead):
        summary += f" · median lead time **{median_lead:.0f} h**"
    st.markdown(summary)
    st.dataframe(leads, hide_index=True, width="stretch", column_config={
        "failure_start": st.column_config.DatetimeColumn("Failure onset", format="DD MMM YYYY HH:mm"),
        "first_alert": st.column_config.DatetimeColumn("First alert", format="DD MMM YYYY HH:mm"),
        "lead_time_h": st.column_config.NumberColumn("Lead time (h)", format="%.0f"),
        "detected": st.column_config.CheckboxColumn("Flagged early"),
        "peak_probability": st.column_config.ProgressColumn("Peak prob. (48 h before)",
                                                            min_value=0, max_value=1, format="%.2f"),
    })


def risk_matrix_fig(preds: pd.DataFrame, threshold: float) -> go.Figure:
    """Bubble chart: x = estimated loss, y = probability, colour = tier, size = anomaly count."""
    max_anomalies = max(float(preds["anomaly_count"].max()) if not preds.empty else 1.0, 1.0)
    fig = go.Figure()
    for tier in RISK_TIERS:
        rows = preds[preds["risk_tier"] == tier]
        if rows.empty:
            continue
        fig.add_trace(go.Scattergl(
            x=rows["estimated_loss_usd"], y=rows["failure_probability"], mode="markers",
            name=f"{theme.tier_label(tier)} ({len(rows):,})",
            marker=dict(color=theme.TIER_COLORS[tier],
                        size=8 + 22 * rows["anomaly_count"] / max_anomalies,   # 8 px to 30 px
                        opacity=0.75 if tier in ("High", "Critical") else 0.45,
                        line=dict(width=1, color=theme.SURFACE)),
            customdata=rows[["machine_id", "full_ts", "anomaly_count", "predicted_failure_mode"]],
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


def importance_fig(features: pd.DataFrame) -> go.Figure:
    """Horizontal bars of feature importance, largest on top."""
    features = features.sort_values("importance")
    fig = go.Figure(go.Bar(
        x=features["importance"], y=features["feature"], orientation="h", marker_color=theme.BLUE,
        text=[f"{value:.3f}" for value in features["importance"]], textposition="outside",
        textfont=dict(color=theme.INK_2, size=11), cliponaxis=False,
        hovertemplate="%{y}<br>importance %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Relative importance", margin=dict(l=150, r=40))
    fig.update_yaxes(showgrid=False)
    return theme.style_fig(fig, 520)


def timeline_fig(preds: pd.DataFrame, episodes: pd.DataFrame, threshold: float) -> go.Figure:
    """Probability line over time, alert dots above the threshold, failures shaded in red."""
    fig = go.Figure()
    for event in episodes.itertuples(index=False):
        fig.add_vrect(x0=event.start, x1=event.end, fillcolor=theme.STATUS["critical"], opacity=0.16,
                      line_width=0, layer="below")
    fig.add_trace(go.Scatter(
        x=preds["full_ts"], y=preds["failure_probability"], mode="lines", name="P(failure 12h)",
        line=dict(color=theme.BLUE, width=2), customdata=preds[["risk_tier"]],
        hovertemplate="%{x|%d %b %Y %H:00}<br>P %{y:.1%} · %{customdata[0]}<extra></extra>",
    ))
    alerts = preds[preds["failure_probability"] >= threshold]
    if not alerts.empty:
        fig.add_trace(go.Scatter(
            x=alerts["full_ts"], y=alerts["failure_probability"], mode="markers", name="Alert",
            marker=dict(color=theme.STATUS["serious"], size=8, line=dict(width=2, color=theme.SURFACE)),
            hoverinfo="skip",
        ))
    fig.add_hline(y=threshold, line=dict(color=theme.INK_2, width=1, dash="dot"),
                  annotation_text=f"threshold {threshold:.2f}", annotation_font_color=theme.INK_2)
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1.02], yaxis_title="Failure probability",
                      hovermode="x unified",
                      xaxis=dict(rangeslider=dict(visible=True, bgcolor="#202020", thickness=0.08)))
    return theme.style_fig(fig, 380)
