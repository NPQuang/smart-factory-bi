"""Smart Factory BI Web App (Module M4).

Run with:   streamlit run app.py

Streamlit + Plotly dashboard on the PostgreSQL Gold star schema, with bcrypt
login / sign-up and one view per role (Admin, Plant Executive, Maintenance
Engineer). See docs/M4_BI_WEB_APP.md.

Flow of one run:
  1. check the database      -> show a help page if it is down
  2. create app tables once  -> and seed the demo accounts
  3. not logged in?          -> show the login / sign-up page
  4. logged in               -> sidebar filters + the pages allowed for the role
"""

from __future__ import annotations

import html

import streamlit as st

# set_page_config must be the first Streamlit call, before the imports below.
st.set_page_config(page_title="Smart Factory BI", page_icon="⚙", layout="wide",
                   initial_sidebar_state="expanded")

from bi_app import auth, data, db, theme  # noqa: E402
from bi_app.config import DB_PARAMS, ROLE_ADMIN, ROLE_ENGINEER, ROLE_EXEC, SHIFTS  # noqa: E402
from bi_app.context import ViewContext, as_date_range  # noqa: E402
from bi_app.views import admin, executive, planner, risk, telemetry  # noqa: E402

# Page title shown in the menu, its icon, URL and drawing function.
PAGES = {
    "executive": ("Executive Overview", ":material/monitoring:", executive.render),
    "telemetry": ("Root-Cause Telemetry", ":material/troubleshoot:", telemetry.render),
    "risk": ("ML Risk Monitor", ":material/radar:", risk.render),
    "planner": ("Action & ROI Planner", ":material/build_circle:", planner.render),
    "admin": ("Admin Panel", ":material/admin_panel_settings:", admin.render),
}

# Which pages each role sees, grouped by menu section.
PAGES_BY_ROLE = {
    ROLE_ADMIN: {"Analytics": ["executive", "telemetry", "risk", "planner"], "Administration": ["admin"]},
    ROLE_EXEC: {"Analytics": ["executive", "planner"]},
    ROLE_ENGINEER: {"Analytics": ["telemetry", "risk", "planner"]},
}


@st.cache_resource(show_spinner="Preparing app tables…")
def bootstrap() -> None:
    """Runs once per server start: create the app tables and the demo accounts."""
    db.ensure_app_schema()
    auth.seed_demo_users()


def render_db_error(error: str) -> None:
    """Help page shown when PostgreSQL cannot be reached."""
    theme.page_header("Database unavailable", "The BI app reads the PostgreSQL Gold star schema.", "Setup")
    st.error(f"Could not connect to PostgreSQL at "
             f"`{DB_PARAMS['host']}:{DB_PARAMS['port']}/{DB_PARAMS['dbname']}`.\n\n`{error}`")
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


def render_user_card(user: dict) -> None:
    """Name, role and plant of the logged-in user, plus the logout button."""
    st.sidebar.markdown(
        f"<div class='user-card'><div class='name'>{html.escape(user['full_name'])}</div>"
        f"<div class='meta'>@{html.escape(user['username'])} · {html.escape(user['role'])}</div>"
        f"<div class='meta'>Plant scope: {html.escape(user['assigned_plant'])}</div></div>",
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Log out", icon=":material/logout:", width="stretch"):
        auth.logout()
        st.rerun()


def render_filters(user: dict) -> ViewContext | None:
    """Sidebar filters (plant, machine, dates, shift). Returns None if there is no data to show."""
    allowed_machines = data.machines_in_scope(user)
    first_hour, last_hour = data.time_bounds()
    if allowed_machines.empty or first_hour is None:
        return None
    data_min, data_max = first_hour.date(), last_hour.date()
    sidebar = st.sidebar

    sidebar.markdown("#### Global filters")
    plants = sorted(allowed_machines["plant_group"].unique())
    chosen_plants = sidebar.multiselect("Plant", plants, default=plants, key="f_plants")

    machine_options = list(allowed_machines.loc[allowed_machines["plant_group"].isin(chosen_plants), "machine_id"])
    chosen_machines = sidebar.multiselect("Machine", machine_options, default=machine_options, key="f_machines")

    picked = sidebar.date_input("Date range", value=(data_min, data_max),
                                min_value=data_min, max_value=data_max, key="f_dates")
    start, end = as_date_range(picked, fallback=(data_min, data_max))

    chosen_shifts = sidebar.multiselect("Shift", SHIFTS, default=list(SHIFTS), key="f_shifts")

    if sidebar.button("Refresh data", icon=":material/refresh:", width="stretch"):
        data.clear_caches()
        st.rerun()
    sidebar.caption(f"Gold layer: {data_min:%d %b %Y} → {data_max:%d %b %Y} · cache 5 min")

    return ViewContext(
        user=user,
        machines=allowed_machines[allowed_machines["machine_id"].isin(chosen_machines)],
        start=start,
        end=end,
        shifts=tuple(chosen_shifts) or SHIFTS,  # no shift selected = all shifts
        settings=data.settings(),
        data_min=data_min,
        data_max=data_max,
    )


def build_navigation(ctx: ViewContext) -> dict[str, list[st.Page]]:
    """Menu sections and pages for the user's role."""
    def make_page(slug: str) -> st.Page:
        title, icon, render = PAGES[slug]
        return st.Page(lambda: render(ctx), title=title, icon=icon, url_path=slug)

    sections = PAGES_BY_ROLE.get(ctx.role, {})
    return {section: [make_page(slug) for slug in slugs] for section, slugs in sections.items()}


def main() -> None:
    theme.inject_css()

    db_ok, _, db_error = db.ping()
    if not db_ok:
        render_db_error(db_error)
        return
    bootstrap()

    user = auth.current_user()
    if user is None:
        plant_groups = sorted(data.machines()["plant_group"].unique())
        auth.render_auth_page(plant_groups)
        return

    render_user_card(user)
    ctx = render_filters(user)
    if ctx is None:
        st.warning("No Gold data visible for your account yet. Run `python scripts/00_generate_dummy_gold.py` "
                   "or the ETL pipeline, or ask an Admin to check your plant assignment.")
        return
    if ctx.machines.empty:
        st.info("Select at least one machine in the sidebar filters.")
        return

    st.navigation(build_navigation(ctx), position="sidebar", expanded=True).run()


main()
