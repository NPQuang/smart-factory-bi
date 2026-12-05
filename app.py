"""Smart Factory BI Web App (Module M4).

    streamlit run app.py

Streamlit + Plotly front-end on the PostgreSQL Gold star schema with bcrypt
sign-up / login and three role-based views (Admin, Plant Executive,
Maintenance Engineer). See docs/M4_BI_WEB_APP.md.
"""

from __future__ import annotations

import html

import streamlit as st

st.set_page_config(page_title="Smart Factory BI", page_icon="⚙", layout="wide",
                   initial_sidebar_state="expanded")

from bi_app import auth, data, db, theme  # noqa: E402  (set_page_config must run first)
from bi_app.config import (DB_PARAMS, ROLE_ADMIN, ROLE_ENGINEER, ROLE_EXEC,  # noqa: E402
                           SHIFTS)
from bi_app.context import ViewContext  # noqa: E402
from bi_app.views import admin, executive, planner, risk, telemetry  # noqa: E402

theme.inject_css()


@st.cache_resource(show_spinner="Preparing app tables…")
def bootstrap() -> None:
    """Run once per server process: create app tables and seed demo users."""
    db.ensure_app_schema()
    auth.seed_demo_users()


def render_db_error(err: str) -> None:
    theme.page_header("Database unavailable", "The BI app reads the PostgreSQL Gold star schema.", "Setup")
    st.error(f"Could not connect to PostgreSQL at "
             f"`{DB_PARAMS['host']}:{DB_PARAMS['port']}/{DB_PARAMS['dbname']}`.\n\n`{err}`")
    st.markdown(
        "**Fix it in two commands** (from the repository root):\n"
        "```bash\n"
        "docker compose -f docker/docker-compose.yml up -d\n"
        "python scripts/00_generate_dummy_gold.py\n"
        "```\n"
        "Then reload this page. Connection settings come from `.env` (see `.env.example`)."
    )
    if st.button("Retry connection", type="primary"):
        st.rerun()


def sidebar_filters(user: dict) -> ViewContext | None:
    scope = data.machines_in_scope(user)
    lo, hi = data.time_bounds()
    sb = st.sidebar

    sb.markdown(
        f"<div class='user-card'><div class='name'>{html.escape(user['full_name'])}</div>"
        f"<div class='meta'>@{html.escape(user['username'])} · {html.escape(user['role'])}</div>"
        f"<div class='meta'>Plant scope: {html.escape(user['assigned_plant'])}</div></div>",
        unsafe_allow_html=True,
    )
    if sb.button("Log out", icon=":material/logout:", width="stretch"):
        auth.logout()
        st.rerun()

    if scope.empty or lo is None:
        return None

    sb.markdown("#### Global filters")
    plants = sorted(scope["plant_group"].unique())
    sel_plants = sb.multiselect("Plant", plants, default=plants, key="f_plants")
    pool = scope[scope["plant_group"].isin(sel_plants)]
    sel_machines = sb.multiselect("Machine", list(pool["machine_id"]), default=list(pool["machine_id"]),
                                  key="f_machines")
    dmin, dmax = lo.date(), hi.date()
    picked = sb.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                           key="f_dates")
    start, end = (picked if isinstance(picked, tuple) and len(picked) == 2 else (dmin, dmax))
    sel_shifts = sb.multiselect("Shift", SHIFTS, default=list(SHIFTS), key="f_shifts")

    if sb.button("Refresh data", icon=":material/refresh:", width="stretch"):
        data.clear_caches()
        st.rerun()
    sb.caption(f"Gold layer: {dmin:%d %b %Y} → {dmax:%d %b %Y} · cache 5 min")

    return ViewContext(
        user=user,
        machines=scope[scope["machine_id"].isin(sel_machines)],
        start=start, end=end, shifts=tuple(sel_shifts) or SHIFTS,
        settings=data.settings(), data_min=dmin, data_max=dmax,
    )


def build_pages(ctx: ViewContext) -> dict:
    def page(fn, title, icon, slug):
        return st.Page(lambda: fn(ctx), title=title, icon=icon, url_path=slug)

    p1 = page(executive.render, "Executive Overview", ":material/monitoring:", "executive")
    p2 = page(telemetry.render, "Root-Cause Telemetry", ":material/troubleshoot:", "telemetry")
    p3 = page(risk.render, "ML Risk Monitor", ":material/radar:", "risk")
    p4 = page(planner.render, "Action & ROI Planner", ":material/build_circle:", "planner")
    p5 = page(admin.render, "Admin Panel", ":material/admin_panel_settings:", "admin")

    if ctx.role == ROLE_ADMIN:
        return {"Analytics": [p1, p2, p3, p4], "Administration": [p5]}
    if ctx.role == ROLE_EXEC:
        return {"Analytics": [p1, p4]}
    if ctx.role == ROLE_ENGINEER:
        return {"Analytics": [p2, p3, p4]}
    return {"Analytics": []}


def main() -> None:
    ok, _, err = db.ping()
    if not ok:
        render_db_error(err)
        return
    bootstrap()

    user = auth.current_user()
    if user is None:
        st.navigation([st.Page(lambda: None, title="Login", url_path="login")], position="hidden")
        groups = sorted(data.machines()["plant_group"].unique()) if not data.machines().empty else []
        auth.render_auth_page(groups)
        return

    ctx = sidebar_filters(user)
    if ctx is None:
        st.warning("No Gold data visible for your account yet. Run `python scripts/00_generate_dummy_gold.py` "
                   "or the ETL pipeline, or ask an Admin to check your plant assignment.")
        return
    if ctx.machines.empty:
        st.info("Select at least one machine in the sidebar filters.")
        return

    st.navigation(build_pages(ctx), position="sidebar", expanded=True).run()


main()
