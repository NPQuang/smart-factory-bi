"""Admin Panel (Admin role only — bonus Feature 8).

* User & role management on dim_users (create, edit role / plant, reset password, delete).
* Threshold settings persisted in app_settings (drive Pages 3 & 4).
* Pipeline health: live PostgreSQL row counts, model versions loaded, and the
  CSV-vs-Parquet storage benchmark from benchmarks/storage_benchmark.json.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import auth, data, db, theme
from bi_app.config import ALL_PLANTS, BENCHMARK_PATH, RISK_TIERS, ROLE_ADMIN, ROLES, load_json
from bi_app.context import ViewContext


def render(ctx: ViewContext) -> None:
    if not ctx.is_admin:  # defence in depth: navigation already hides this page
        st.error("Admins only.")
        return
    theme.page_header("Admin Panel", "Users, thresholds and Big Data pipeline health.", "Administration")
    t_users, t_thr, t_health = st.tabs(["Users & roles", "Thresholds", "Pipeline health"])
    with t_users:
        _users(ctx)
    with t_thr:
        _thresholds(ctx)
    with t_health:
        _health()


# ------------------------------------------------------------------ users
def _users(ctx: ViewContext) -> None:
    users = data.users()
    plants = [ALL_PLANTS, *sorted(data.machines()["plant_group"].unique())]
    counts = users["role"].value_counts()
    theme.kpi_row([("Users", f"{len(users)}", "rows in dim_users")]
                  + [(r, f"{int(counts.get(r, 0))}", "accounts") for r in ROLES])

    theme.section("Edit roles & plant assignments", "Change cells, then save. You cannot demote yourself.")
    edited = st.data_editor(
        users, hide_index=True, width="stretch", key="users_editor",
        disabled=["user_id", "username", "created_at"],
        column_config={
            "role": st.column_config.SelectboxColumn("Role", options=list(ROLES), required=True),
            "assigned_plant": st.column_config.SelectboxColumn("Assigned plant", options=plants, required=True),
            "created_at": st.column_config.DatetimeColumn("Created", format="DD MMM YYYY HH:mm"),
        },
    )
    diff_cols = ["full_name", "role", "assigned_plant"]
    changed = edited[(edited[diff_cols] != users[diff_cols]).any(axis=1)]
    if st.button("Save user changes", disabled=changed.empty, type="primary", icon=":material/save:"):
        me = ctx.user["user_id"]
        if ((changed["user_id"] == me) & (changed["role"] != ROLE_ADMIN)).any():
            st.error("You cannot remove your own Admin role.")
        elif changed["full_name"].str.strip().eq("").any():
            st.error("Full name cannot be empty.")
        else:
            db.execute_many(
                "UPDATE dim_users SET full_name = %s, role = %s, assigned_plant = %s WHERE user_id = %s",
                [(r.full_name.strip(), r.role, r.assigned_plant, int(r.user_id)) for r in changed.itertuples()])
            data.clear_caches()
            st.toast(f"Updated {len(changed)} user(s).", icon="✅")
            st.rerun()

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Create user** (any role)")
        with st.form("admin_create_user", clear_on_submit=True, border=False):
            a, b = st.columns(2)
            uname = a.text_input("Username")
            fname = b.text_input("Full name")
            role = a.selectbox("Role", ROLES)
            plant = b.selectbox("Assigned plant", plants)
            pw = st.text_input("Initial password", type="password")
            if st.form_submit_button("Create", icon=":material/person_add:"):
                ok, msg = auth.create_user(uname, fname, pw, role, plant)
                (st.success if ok else st.error)(msg)
                if ok:
                    data.clear_caches()
    with c2, st.container(border=True):
        st.markdown("**Reset password / delete user**")
        others = users[users["user_id"] != ctx.user["user_id"]]
        target = st.selectbox("User", list(users["username"]), key="admin_target")
        new_pw = st.text_input("New password", type="password", key="admin_new_pw")
        x, y = st.columns(2)
        if x.button("Reset password", icon=":material/key:"):
            if err := auth.validate_password(new_pw):
                st.error(err)
            else:
                db.execute("UPDATE dim_users SET password_hash = %s WHERE username = %s",
                           (auth.hash_password(new_pw), target))
                st.success(f"Password reset for {target}.")
        if y.button("Delete user", icon=":material/delete:", disabled=target not in set(others["username"])):
            db.execute("DELETE FROM dim_users WHERE username = %s AND user_id <> %s", (target, ctx.user["user_id"]))
            data.clear_caches()
            st.toast(f"Deleted {target}.", icon="🗑️")
            st.rerun()
        st.caption("You cannot delete your own account.")


# ------------------------------------------------------------------ thresholds
def _thresholds(ctx: ViewContext) -> None:
    s = ctx.settings
    theme.section("Alerting & queue thresholds",
                  "Persisted in `app_settings`; applied instantly to the ML Risk Monitor and the maintenance queue.")
    with st.form("thresholds"):
        a, b = st.columns(2)
        thr = a.slider("ML alert threshold (probability)", 0.05, 0.95, float(s["alert_threshold"]), 0.005,
                       help="Defaults to the M3 winner's tuned threshold in ml_evaluation_metrics.json.")
        tier = b.select_slider("Minimum tier shown in the maintenance queue", RISK_TIERS,
                               value=s.get("queue_min_tier", "High"))
        look = a.slider("Default queue look-back (h)", 1, 72, int(s["queue_lookback_hours"]))
        cost = b.number_input("Default preventive inspection cost ($)", 50, 5000, int(float(s["inspection_cost_usd"])),
                              step=50)
        if st.form_submit_button("Save thresholds", type="primary", icon=":material/tune:"):
            data.save_settings({"alert_threshold": f"{thr:.3f}", "queue_min_tier": tier,
                                "queue_lookback_hours": str(look), "inspection_cost_usd": str(cost)},
                               ctx.user["username"])
            st.toast("Thresholds saved.", icon="✅")
            st.rerun()
    hist = db.query_df("SELECT setting_key, setting_value, updated_by, updated_at FROM app_settings ORDER BY setting_key")
    if not hist.empty:
        st.dataframe(hist, hide_index=True, width="stretch")


# ------------------------------------------------------------------ health
def _health() -> None:
    ok, ms, err = db.ping()
    stats = data.table_stats()
    bench = load_json(BENCHMARK_PATH) or {}
    fact_rows = stats.loc[stats["table"].str.startswith("fact_"), "rows"].fillna(0).sum()
    theme.kpi_row([
        ("PostgreSQL", "Online" if ok else "Offline", f"ping {ms:.0f} ms" if ok else err[:60]),
        ("Fact rows (Gold)", f"{int(fact_rows):,}", "fact_operations + predictions + actions"),
        ("Raw telemetry rows", f"{bench.get('raw_rows', 0):,}", "MetroPT-3 sensor readings"),
        ("Parquet compression", f"{bench.get('compression_savings_pct', 0):.1f}%",
         f"{bench.get('csv_size_mb', 0)} MB → {bench.get('parquet_size_mb', 0)} MB"),
        ("Query speed-up", f"{bench.get('csv_read_sec', 0) / max(bench.get('parquet_filtered_query_sec', 1), 1e-9):.2f}×",
         "filtered Parquet vs. raw CSV"),
    ], accent=[theme.STATUS["good"] if ok else theme.STATUS["critical"], None, None, None, None])

    left, right = st.columns([1, 1.2])
    with left:
        theme.section("Live table row counts", "PostgreSQL `smart_factory_dw`")
        st.dataframe(stats, hide_index=True, width="stretch",
                     column_config={"rows": st.column_config.NumberColumn("Rows", format="%d")})
        theme.section("Model versions loaded in fact_predictions")
        st.dataframe(data.model_versions(), hide_index=True, width="stretch")
    with right:
        theme.section("Storage benchmark · CSV (Bronze) vs. Parquet (Silver)",
                      "From benchmarks/storage_benchmark.json (spark_jobs/02).")
        if bench:
            theme.show(_bench_fig(bench), key="bench")
            st.caption(f"{bench.get('failed_sensor_rows', 0):,} failure-interval rows · Parquet write "
                       f"{bench.get('parquet_write_sec', 0)} s · month-partitioned.")
        else:
            st.info("benchmarks/storage_benchmark.json not found.")


def _bench_fig(b: dict) -> go.Figure:
    # Two panels (size, time) instead of one dual-axis chart.
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Storage size (MB)", "Read / query time (s)"),
                        horizontal_spacing=0.14)
    labels = ["Raw CSV", "Parquet"]
    for col, vals, fmt in ((1, [b.get("csv_size_mb", 0), b.get("parquet_size_mb", 0)], "{:.1f} MB"),
                           (2, [b.get("csv_read_sec", 0), b.get("parquet_filtered_query_sec", 0)], "{:.2f} s")):
        fig.add_trace(go.Bar(x=labels, y=vals, marker_color=[theme.ORANGE, theme.BLUE],
                             text=[fmt.format(v) for v in vals], textposition="outside",
                             textfont=dict(color=theme.INK), cliponaxis=False,
                             hovertemplate="%{x}: %{y}<extra></extra>"), row=1, col=col)
    fig.update_annotations(font=dict(color=theme.INK_2, size=12))
    fig.update_layout(showlegend=False, margin=dict(t=60))
    fig.update_yaxes(rangemode="tozero")
    return theme.style_fig(fig, 360)
