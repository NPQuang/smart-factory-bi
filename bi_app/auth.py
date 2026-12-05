"""Sign-up / login backed by `dim_users` with bcrypt password hashing."""

from __future__ import annotations

import re

import bcrypt
import psycopg2.errors
import streamlit as st

from bi_app import db
from bi_app.config import ALL_PLANTS, DEMO_USERS, ROLE_ENGINEER, ROLES, SIGNUP_ROLES

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LEN = 6
MAX_PASSWORD_BYTES = 72  # bcrypt only uses the first 72 bytes and bcrypt>=5 rejects more


# ------------------------------------------------------------------ hashing
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:  # malformed hash or >72-byte password
        return False


def validate_password(password: str, confirm: str | None = None) -> str | None:
    if len(password) < MIN_PASSWORD_LEN:
        return f"Password must be at least {MIN_PASSWORD_LEN} characters."
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return f"Password must be at most {MAX_PASSWORD_BYTES} bytes."
    if confirm is not None and password != confirm:
        return "Passwords do not match."
    return None


# ------------------------------------------------------------------ users
def seed_demo_users() -> int:
    """Seed the 3 demo accounts when dim_users is empty (see 02_init SQL note)."""
    (count,) = db.fetch_one("SELECT COUNT(*) FROM dim_users")
    if count:
        return 0
    rows = [(u, n, hash_password(p), r, plant) for u, n, p, r, plant in DEMO_USERS]
    return db.execute_many(
        "INSERT INTO dim_users (username, full_name, password_hash, role, assigned_plant) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (username) DO NOTHING",
        rows,
    )


def authenticate(username: str, password: str) -> dict | None:
    row = db.fetch_one(
        "SELECT user_id, username, full_name, password_hash, role, assigned_plant "
        "FROM dim_users WHERE username = %s",
        (username.strip().lower(),),
    )
    if row is None:
        # Spend comparable time so response timing does not reveal valid usernames.
        verify_password(password, "$2b$12$" + "." * 53)
        return None
    user_id, uname, full_name, pw_hash, role, plant = row
    if not verify_password(password, pw_hash):
        return None
    return {"user_id": user_id, "username": uname, "full_name": full_name,
            "role": role, "assigned_plant": plant}


def create_user(username: str, full_name: str, password: str, role: str,
                assigned_plant: str, allowed_roles=ROLES) -> tuple[bool, str]:
    username = username.strip().lower()
    full_name = full_name.strip()
    if not USERNAME_RE.match(username):
        return False, "Username: 3–30 chars, lowercase letters, digits, '.', '_' or '-'."
    if not full_name:
        return False, "Full name is required."
    if role not in allowed_roles:
        return False, "Invalid role."
    if err := validate_password(password):
        return False, err
    try:
        db.execute(
            "INSERT INTO dim_users (username, full_name, password_hash, role, assigned_plant) "
            "VALUES (%s, %s, %s, %s, %s)",
            (username, full_name, hash_password(password), role, assigned_plant),
        )
    except psycopg2.errors.UniqueViolation:
        return False, f"Username '{username}' is already taken."
    return True, f"Account '{username}' created."


# ------------------------------------------------------------------ session
def current_user() -> dict | None:
    return st.session_state.get("user")


def logout() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def render_auth_page(plant_groups: list[str]) -> None:
    """Centered Login / Sign-Up card shown to anonymous visitors."""
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown(
            "<div class='auth-brand'><span class='auth-logo'>⚙</span>"
            "<h1>Smart Factory BI</h1>"
            "<p>Predictive Maintenance &amp; OEE Intelligence · MetroPT-3</p></div>",
            unsafe_allow_html=True,
        )
        tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

        with tab_login, st.form("login_form", border=False):
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pw")
            if st.form_submit_button("Log in", type="primary", width="stretch"):
                user = authenticate(username, password) if username and password else None
                if user:
                    st.session_state["user"] = user
                    st.rerun()
                st.error("Invalid username or password.")

        with tab_signup, st.form("signup_form", border=False, clear_on_submit=False):
            full_name = st.text_input("Full name")
            new_user = st.text_input("Username", help="Lowercase letters, digits, '.', '_' or '-'")
            role = st.selectbox("Role", SIGNUP_ROLES,
                                help="Admin accounts are granted by an existing Admin.")
            plant = st.selectbox(
                "Assigned plant", [ALL_PLANTS, *plant_groups],
                help="Maintenance Engineers only see machines of their assigned plant.",
            )
            pw = st.text_input("Password", type="password")
            pw2 = st.text_input("Confirm password", type="password")
            if st.form_submit_button("Create account", type="primary", width="stretch"):
                if role == ROLE_ENGINEER and plant == ALL_PLANTS:
                    st.error("Maintenance Engineers must be assigned to one plant.")
                elif err := validate_password(pw, pw2):
                    st.error(err)
                else:
                    ok, msg = create_user(new_user, full_name, pw, role, plant,
                                          allowed_roles=SIGNUP_ROLES)
                    if ok:
                        st.success(msg + " You can now log in.")
                    else:
                        st.error(msg)

        with st.expander("Demo accounts (for graders & presenters)"):
            st.markdown(
                "| Username | Password | Role |\n|---|---|---|\n"
                + "\n".join(f"| `{u}` | `{p}` | {r} ({plant}) |" for u, _, p, r, plant in DEMO_USERS)
            )
