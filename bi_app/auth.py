"""Login and sign-up, backed by the dim_users table.

Passwords are never stored in clear text: we store a bcrypt hash and compare
against it at login.
"""

from __future__ import annotations

import re

import bcrypt
import psycopg2.errors
import streamlit as st

from bi_app import db
from bi_app.config import ALL_PLANTS, DEMO_USERS, ROLE_ENGINEER, ROLES, SIGNUP_ROLES

USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LENGTH = 6
MAX_PASSWORD_BYTES = 72  # bcrypt ignores anything after 72 bytes, so we refuse longer passwords

# Hash used when the username does not exist, so a wrong username takes as long
# to reject as a wrong password (the response time does not reveal valid usernames).
DUMMY_HASH = bcrypt.hashpw(b"not-a-real-password", bcrypt.gensalt()).decode("utf-8")


# ============================================================ passwords
def hash_password(password: str) -> str:
    """Return the bcrypt hash of a password (a new random salt each time)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """True if the password matches the stored hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:  # malformed hash or password longer than 72 bytes
        return False


def validate_password(password: str, confirm: str | None = None) -> str | None:
    """Return an error message, or None if the password is acceptable."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        return f"Password must be at most {MAX_PASSWORD_BYTES} bytes."
    if confirm is not None and password != confirm:
        return "Passwords do not match."
    return None


# ============================================================ users table
def seed_demo_users() -> None:
    """Create the 3 demo accounts the first time the app starts (empty dim_users)."""
    (user_count,) = db.fetch_one("SELECT COUNT(*) FROM dim_users")
    if user_count > 0:
        return
    rows = [(username, full_name, hash_password(password), role, plant)
            for username, full_name, password, role, plant in DEMO_USERS]
    db.execute_many(
        "INSERT INTO dim_users (username, full_name, password_hash, role, assigned_plant) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (username) DO NOTHING",
        rows,
    )


def authenticate(username: str, password: str) -> dict | None:
    """Return the user (without the hash) if the credentials are valid, else None."""
    row = db.fetch_one(
        "SELECT user_id, username, full_name, password_hash, role, assigned_plant "
        "FROM dim_users WHERE username = %s",
        (username.strip().lower(),),
    )
    if row is None:
        verify_password(password, DUMMY_HASH)  # same delay as a real check
        return None

    user_id, username, full_name, password_hash, role, assigned_plant = row
    if not verify_password(password, password_hash):
        return None
    return {"user_id": user_id, "username": username, "full_name": full_name,
            "role": role, "assigned_plant": assigned_plant}


def create_user(username: str, full_name: str, password: str, role: str,
                assigned_plant: str, allowed_roles=ROLES) -> tuple[bool, str]:
    """Validate the inputs and insert a new user. Returns (success, message)."""
    username = username.strip().lower()
    full_name = full_name.strip()

    if not USERNAME_PATTERN.match(username):
        return False, "Username: 3-30 chars, lowercase letters, digits, '.', '_' or '-'."
    if not full_name:
        return False, "Full name is required."
    if role not in allowed_roles:
        return False, "Invalid role."
    error = validate_password(password)
    if error:
        return False, error

    try:
        db.execute(
            "INSERT INTO dim_users (username, full_name, password_hash, role, assigned_plant) "
            "VALUES (%s, %s, %s, %s, %s)",
            (username, full_name, hash_password(password), role, assigned_plant),
        )
    except psycopg2.errors.UniqueViolation:
        return False, f"Username '{username}' is already taken."
    return True, f"Account '{username}' created."


# ============================================================ session
def current_user() -> dict | None:
    """The logged-in user, or None."""
    return st.session_state.get("user")


def logout() -> None:
    """Forget everything stored for this browser session."""
    st.session_state.clear()


# ============================================================ login page
def render_auth_page(plant_groups: list[str]) -> None:
    """Centered card with a 'Log in' tab and a 'Sign up' tab."""
    _, center, _ = st.columns([1, 1.3, 1])
    with center:
        st.markdown(
            "<div class='auth-brand'><span class='auth-logo'>⚙</span>"
            "<h1>Smart Factory BI</h1>"
            "<p>Predictive Maintenance &amp; OEE Intelligence · MetroPT-3</p></div>",
            unsafe_allow_html=True,
        )
        tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
        with tab_login:
            render_login_form()
        with tab_signup:
            render_signup_form(plant_groups)
        render_demo_accounts()


def render_login_form() -> None:
    """Username + password; on success the user is stored in the session."""
    with st.form("login_form", border=False):
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pw")
        if not st.form_submit_button("Log in", type="primary", width="stretch"):
            return
    user = authenticate(username, password) if username and password else None
    if user is None:
        st.error("Invalid username or password.")
        return
    st.session_state["user"] = user
    st.rerun()


def render_signup_form(plant_groups: list[str]) -> None:
    """Self-service sign-up. Admin is not offered: an Admin grants it later."""
    with st.form("signup_form", border=False):
        full_name = st.text_input("Full name")
        username = st.text_input("Username", help="Lowercase letters, digits, '.', '_' or '-'")
        role = st.selectbox("Role", SIGNUP_ROLES, help="Admin accounts are granted by an existing Admin.")
        plant = st.selectbox("Assigned plant", [ALL_PLANTS, *plant_groups],
                             help="Maintenance Engineers only see machines of their assigned plant.")
        password = st.text_input("Password", type="password")
        confirm = st.text_input("Confirm password", type="password")
        if not st.form_submit_button("Create account", type="primary", width="stretch"):
            return

    if role == ROLE_ENGINEER and plant == ALL_PLANTS:
        st.error("Maintenance Engineers must be assigned to one plant.")
        return
    error = validate_password(password, confirm)
    if error:
        st.error(error)
        return
    ok, message = create_user(username, full_name, password, role, plant, allowed_roles=SIGNUP_ROLES)
    if ok:
        st.success(message + " You can now log in.")
    else:
        st.error(message)


def render_demo_accounts() -> None:
    """Expandable table with the demo logins (for graders and presenters)."""
    with st.expander("Demo accounts (for graders & presenters)"):
        lines = ["| Username | Password | Role |", "|---|---|---|"]
        for username, _, password, role, plant in DEMO_USERS:
            lines.append(f"| `{username}` | `{password}` | {role} ({plant}) |")
        st.markdown("\n".join(lines))
