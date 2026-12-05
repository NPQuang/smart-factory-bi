"""Admin Panel (Admin role only - bonus Feature 8).

* Users & roles: edit role / plant / name, create users, reset passwords, delete users.
* Thresholds: settings saved in app_settings and used by Pages 3 and 4.
* Pipeline health: live PostgreSQL row counts, loaded model versions and the
  CSV-vs-Parquet storage benchmark (benchmarks/storage_benchmark.json).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bi_app import auth, data, db, theme
from bi_app.config import ALL_PLANTS, BENCHMARK_PATH, RISK_TIERS, ROLE_ADMIN, ROLES, load_json
from bi_app.context import ViewContext

EDITABLE_USER_COLUMNS = ["full_name", "role", "assigned_plant"]


def render(ctx: ViewContext) -> None:
    """Draw the three Admin tabs."""
    if not ctx.is_admin:  # the menu already hides this page; this is a second safety check
        st.error("Admins only.")
        return
    theme.page_header("Admin Panel", "Users, thresholds and Big Data pipeline health.", "Administration")
    tab_users, tab_thresholds, tab_health = st.tabs(["Users & roles", "Thresholds", "Pipeline health"])
    with tab_users:
        render_users(ctx)
    with tab_thresholds:
        render_thresholds(ctx)
    with tab_health:
        render_health()


# ============================================================ users
def render_users(ctx: ViewContext) -> None:
    """User table + 'create user' and 'reset / delete' boxes."""
    users = data.users()
    plants = [ALL_PLANTS, *sorted(data.machines()["plant_group"].unique())]

    role_counts = users["role"].value_counts()
    tiles = [("Users", f"{len(users)}", "rows in dim_users")]
    tiles += [(role, f"{int(role_counts.get(role, 0))}", "accounts") for role in ROLES]
    theme.kpi_row(tiles)

    render_user_editor(ctx, users, plants)

    col_create, col_manage = st.columns(2)
    with col_create, st.container(border=True):
        render_create_user(plants)
    with col_manage, st.container(border=True):
        render_reset_or_delete(ctx, users)


def render_user_editor(ctx: ViewContext, users: pd.DataFrame, plants: list[str]) -> None:
    """Editable user table; 'Save' writes only the rows that changed."""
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
    is_changed = (edited[EDITABLE_USER_COLUMNS] != users[EDITABLE_USER_COLUMNS]).any(axis=1)
    changed = edited[is_changed]

    if not st.button("Save user changes", disabled=changed.empty, type="primary", icon=":material/save:"):
        return
    demotes_self = (changed["user_id"] == ctx.user["user_id"]) & (changed["role"] != ROLE_ADMIN)
    if demotes_self.any():
        st.error("You cannot remove your own Admin role.")
        return
    if changed["full_name"].str.strip().eq("").any():
        st.error("Full name cannot be empty.")
        return

    db.execute_many(
        "UPDATE dim_users SET full_name = %s, role = %s, assigned_plant = %s WHERE user_id = %s",
        [(row.full_name.strip(), row.role, row.assigned_plant, int(row.user_id)) for row in changed.itertuples()],
    )
    data.clear_caches()
    st.toast(f"Updated {len(changed)} user(s).", icon="✅")
    st.rerun()


def render_create_user(plants: list[str]) -> None:
    """Form to create a user with any role (Admins only, unlike public sign-up)."""
    st.markdown("**Create user** (any role)")
    with st.form("admin_create_user", clear_on_submit=True, border=False):
        col_left, col_right = st.columns(2)
        username = col_left.text_input("Username")
        full_name = col_right.text_input("Full name")
        role = col_left.selectbox("Role", ROLES)
        plant = col_right.selectbox("Assigned plant", plants)
        password = st.text_input("Initial password", type="password")
        if st.form_submit_button("Create", icon=":material/person_add:"):
            ok, message = auth.create_user(username, full_name, password, role, plant)
            if ok:
                st.success(message)
                data.clear_caches()
            else:
                st.error(message)


def render_reset_or_delete(ctx: ViewContext, users: pd.DataFrame) -> None:
    """Pick a user, then reset their password or delete them (never yourself)."""
    st.markdown("**Reset password / delete user**")
    target = st.selectbox("User", list(users["username"]), key="admin_target")
    new_password = st.text_input("New password", type="password", key="admin_new_pw")
    is_self = target == ctx.user["username"]

    col_reset, col_delete = st.columns(2)
    if col_reset.button("Reset password", icon=":material/key:"):
        error = auth.validate_password(new_password)
        if error:
            st.error(error)
        else:
            db.execute("UPDATE dim_users SET password_hash = %s WHERE username = %s",
                       (auth.hash_password(new_password), target))
            st.success(f"Password reset for {target}.")
    if col_delete.button("Delete user", icon=":material/delete:", disabled=is_self):
        db.execute("DELETE FROM dim_users WHERE username = %s AND user_id <> %s", (target, ctx.user["user_id"]))
        data.clear_caches()
        st.toast(f"Deleted {target}.", icon="🗑️")
        st.rerun()
    st.caption("You cannot delete your own account.")


# ============================================================ thresholds
def render_thresholds(ctx: ViewContext) -> None:
    """Form for the Admin settings, followed by the stored values."""
    current = ctx.settings
    theme.section("Alerting & queue thresholds",
                  "Saved in `app_settings` and applied at once to the ML Risk Monitor and the maintenance queue.")
    with st.form("thresholds"):
        col_left, col_right = st.columns(2)
        threshold = col_left.slider(
            "ML alert threshold (probability)", 0.05, 0.95, float(current["alert_threshold"]), 0.005,
            help="Defaults to the M3 model's tuned threshold in ml_evaluation_metrics.json.")
        min_tier = col_right.select_slider("Minimum tier shown in the maintenance queue", RISK_TIERS,
                                           value=current.get("queue_min_tier", "High"))
        lookback = col_left.slider("Default queue look-back (h)", 1, 72, int(current["queue_lookback_hours"]))
        inspection_cost = col_right.number_input("Default preventive inspection cost ($)", 50, 5000,
                                                 int(float(current["inspection_cost_usd"])), step=50)
        if st.form_submit_button("Save thresholds", type="primary", icon=":material/tune:"):
            data.save_settings({
                "alert_threshold": f"{threshold:.3f}",
                "queue_min_tier": min_tier,
                "queue_lookback_hours": str(lookback),
                "inspection_cost_usd": str(inspection_cost),
            }, ctx.user["username"])
            st.toast("Thresholds saved.", icon="✅")
            st.rerun()

    stored = db.query_df("SELECT setting_key, setting_value, updated_by, updated_at "
                         "FROM app_settings ORDER BY setting_key")
    if not stored.empty:
        st.dataframe(stored, hide_index=True, width="stretch")


# ============================================================ pipeline health
def render_health() -> None:
    """Database status, table sizes, model versions and the storage benchmark."""
    db_ok, ping_ms, db_error = db.ping()
    stats = data.table_stats()
    bench = load_json(BENCHMARK_PATH) or {}

    fact_rows = int(stats.loc[stats["table"].str.startswith("fact_"), "rows"].fillna(0).sum())
    csv_seconds = bench.get("csv_read_sec", 0)
    parquet_seconds = bench.get("parquet_filtered_query_sec", 0) or 1e-9  # avoid division by zero
    theme.kpi_row([
        ("PostgreSQL", "Online" if db_ok else "Offline", f"ping {ping_ms:.0f} ms" if db_ok else db_error[:60]),
        ("Fact rows (Gold)", f"{fact_rows:,}", "fact_operations + predictions + actions"),
        ("Raw telemetry rows", f"{bench.get('raw_rows', 0):,}", "MetroPT-3 sensor readings"),
        ("Parquet compression", f"{bench.get('compression_savings_pct', 0):.1f}%",
         f"{bench.get('csv_size_mb', 0)} MB → {bench.get('parquet_size_mb', 0)} MB"),
        ("Query speed-up", f"{csv_seconds / parquet_seconds:.2f}×", "filtered Parquet vs. raw CSV"),
    ], accent=[theme.STATUS["good"] if db_ok else theme.STATUS["critical"], None, None, None, None])

    col_tables, col_bench = st.columns([1, 1.2])
    with col_tables:
        theme.section("Live table row counts", "PostgreSQL `smart_factory_dw`")
        st.dataframe(stats, hide_index=True, width="stretch",
                     column_config={"rows": st.column_config.NumberColumn("Rows", format="%d")})
        theme.section("Model versions loaded in fact_predictions")
        st.dataframe(data.model_versions(), hide_index=True, width="stretch")
    with col_bench:
        theme.section("Storage benchmark · CSV (Bronze) vs. Parquet (Silver)",
                      "From benchmarks/storage_benchmark.json (spark_jobs/02).")
        if not bench:
            st.info("benchmarks/storage_benchmark.json not found.")
            return
        theme.show(benchmark_fig(bench), key="bench")
        st.caption(f"{bench.get('failed_sensor_rows', 0):,} failure-interval rows · Parquet write "
                   f"{bench.get('parquet_write_sec', 0)} s · month-partitioned.")


def benchmark_fig(bench: dict) -> go.Figure:
    """Two side-by-side panels (size and time) instead of one chart with two y-axes."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Storage size (MB)", "Read / query time (s)"),
                        horizontal_spacing=0.14)
    panels = [
        # (column, [csv value, parquet value], label format)
        (1, [bench.get("csv_size_mb", 0), bench.get("parquet_size_mb", 0)], "{:.1f} MB"),
        (2, [bench.get("csv_read_sec", 0), bench.get("parquet_filtered_query_sec", 0)], "{:.2f} s"),
    ]
    for column, values, label_format in panels:
        fig.add_trace(go.Bar(
            x=["Raw CSV", "Parquet"], y=values, marker_color=[theme.ORANGE, theme.BLUE],
            text=[label_format.format(value) for value in values], textposition="outside",
            textfont=dict(color=theme.INK), cliponaxis=False,
            hovertemplate="%{x}: %{y}<extra></extra>",
        ), row=1, col=column)
    fig.update_annotations(font=dict(color=theme.INK_2, size=12))
    fig.update_layout(showlegend=False, margin=dict(t=60))
    fig.update_yaxes(rangemode="tozero")
    return theme.style_fig(fig, 360)
