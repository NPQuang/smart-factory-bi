"""Data access for the dashboard.

* Cached SQL queries on the PostgreSQL Gold star schema (results are kept 5 minutes).
* Small pandas helpers that turn hourly rows into failure events and alert lead times.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from bi_app import db
from bi_app.config import ALL_PLANTS, MACHINE_META_PATH, ROLE_ENGINEER, default_settings, load_json

CACHE_SECONDS = 300
SPEC_KEYS = ("oil_temp_warn_c", "oil_temp_crit_c", "dv_pressure_warn_bar")


def clear_caches() -> None:
    """Forget cached query results (call after every write to the database)."""
    st.cache_data.clear()


def plant_group(plant_name: str) -> str:
    """'Plant North - Line A' -> 'Plant North' (the value stored in dim_users.assigned_plant)."""
    return plant_name.split(" - ")[0].strip()


def day_range(start: date, end: date) -> tuple[datetime, datetime]:
    """Turn two dates into [start 00:00, day after end 00:00) for SQL filters."""
    first = datetime.combine(start, datetime.min.time())
    after_last = datetime.combine(end + timedelta(days=1), datetime.min.time())
    return first, after_last


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """DataFrame -> CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


# ============================================================ dimensions
@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def machines() -> pd.DataFrame:
    """dim_machine plus the plant group and the warning limits from machine_metadata.json."""
    df = db.query_df("SELECT * FROM dim_machine ORDER BY machine_id")
    df["plant_group"] = df["plant_name"].map(plant_group)

    specs_by_machine = {}
    for machine in load_json(MACHINE_META_PATH) or []:
        specs_by_machine[machine["machine_id"]] = machine.get("maintenance_specs", {})

    for key in SPEC_KEYS:
        df[key] = [specs_by_machine.get(mid, {}).get(key) for mid in df["machine_id"]]
    return df


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def failure_types() -> pd.DataFrame:
    """The failure catalog (dim_failure_type)."""
    return db.query_df("SELECT * FROM dim_failure_type ORDER BY failure_type_id")


def machines_in_scope(user: dict) -> pd.DataFrame:
    """Machines the user may see: engineers only see their assigned plant."""
    df = machines()
    if user["role"] == ROLE_ENGINEER and user["assigned_plant"] != ALL_PLANTS:
        df = df[df["plant_group"] == user["assigned_plant"]]
    return df


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def time_bounds() -> tuple[datetime | None, datetime | None]:
    """First and last hour present in fact_operations."""
    row = db.fetch_one(
        "SELECT MIN(t.full_ts), MAX(t.full_ts) FROM fact_operations o "
        "JOIN dim_time t ON o.time_id = t.time_id"
    )
    return (row[0], row[1]) if row else (None, None)


# ============================================================ facts
@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Querying fact_operations…")
def operations(machine_ids: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    """Hourly telemetry rows joined with time, machine and failure type."""
    first, after_last = day_range(start, end)
    df = db.query_df(
        """
        SELECT o.*, t.full_ts, t.date_val, t.shift_name, t.hour_of_day,
               m.machine_name, m.plant_name, m.downtime_cost_per_hr,
               f.failure_name, f.failure_code, f.severity
        FROM fact_operations o
        JOIN dim_time t         ON o.time_id = t.time_id
        JOIN dim_machine m      ON o.machine_id = m.machine_id
        JOIN dim_failure_type f ON o.failure_type_id = f.failure_type_id
        WHERE o.machine_id = ANY(%s) AND t.full_ts >= %s AND t.full_ts < %s
        ORDER BY o.machine_id, t.full_ts
        """,
        (list(machine_ids), first, after_last),
    )
    if not df.empty:
        df["full_ts"] = pd.to_datetime(df["full_ts"])
        df["date_val"] = pd.to_datetime(df["date_val"])
    return df


@st.cache_data(ttl=CACHE_SECONDS, show_spinner="Querying fact_predictions…")
def predictions(machine_ids: tuple[str, ...], start: datetime, end: datetime) -> pd.DataFrame:
    """ML risk scores in [start, end), with machine, failure mode and the hour's anomaly count."""
    df = db.query_df(
        """
        SELECT p.*, t.full_ts, t.shift_name,
               m.machine_name, m.plant_name,
               f.failure_name AS predicted_failure_mode, f.severity,
               f.avg_preventive_cost, f.avg_repair_cost, f.recommended_action,
               COALESCE(o.anomaly_count, 0) AS anomaly_count,
               COALESCE(o.is_failed, 0) AS is_failed
        FROM fact_predictions p
        JOIN dim_time t         ON p.time_id = t.time_id
        JOIN dim_machine m      ON p.machine_id = m.machine_id
        JOIN dim_failure_type f ON p.predicted_failure_id = f.failure_type_id
        LEFT JOIN fact_operations o ON o.time_id = p.time_id AND o.machine_id = p.machine_id
        WHERE p.machine_id = ANY(%s) AND t.full_ts >= %s AND t.full_ts < %s
        ORDER BY p.machine_id, t.full_ts
        """,
        (list(machine_ids), start, end),
    )
    if not df.empty:
        df["full_ts"] = pd.to_datetime(df["full_ts"])
    return df


def predictions_for_dates(machine_ids: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    """Same as predictions(), but with whole days."""
    return predictions(machine_ids, *day_range(start, end))


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def maintenance_actions(machine_ids: tuple[str, ...]) -> pd.DataFrame:
    """Work orders written by the app, newest first."""
    return db.query_df(
        """
        SELECT a.action_id, a.machine_id, m.plant_name, a.recommended_action, a.status,
               a.estimated_cost_usd, a.scheduled_by, a.created_at
        FROM fact_maintenance_actions a
        LEFT JOIN dim_machine m ON a.machine_id = m.machine_id
        WHERE a.machine_id = ANY(%s)
        ORDER BY a.created_at DESC, a.action_id DESC
        """,
        (list(machine_ids),),
    )


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def users() -> pd.DataFrame:
    """All app users (without password hashes)."""
    return db.query_df(
        "SELECT user_id, username, full_name, role, assigned_plant, created_at "
        "FROM dim_users ORDER BY user_id"
    )


# ============================================================ admin / health
MONITORED_TABLES = ("dim_machine", "dim_time", "dim_failure_type", "fact_operations",
                    "fact_predictions", "dim_users", "fact_maintenance_actions", "app_settings")


@st.cache_data(ttl=60, show_spinner=False)
def table_stats() -> pd.DataFrame:
    """Row count and disk size of each warehouse table."""
    rows = []
    for table in MONITORED_TABLES:
        try:
            # Table names come from the fixed list above, so the f-string is safe.
            (row_count,) = db.fetch_one(f"SELECT COUNT(*) FROM {table}")
            (size,) = db.fetch_one("SELECT pg_size_pretty(pg_total_relation_size(%s))", (table,))
        except Exception:  # noqa: BLE001 - a missing table is shown, not raised
            row_count, size = None, "missing"
        rows.append({"table": table, "rows": row_count, "size": size})
    return pd.DataFrame(rows)


@st.cache_data(ttl=60, show_spinner=False)
def model_versions() -> pd.DataFrame:
    """Which model version produced the predictions of each machine."""
    return db.query_df(
        """
        SELECT p.model_version, p.machine_id, COUNT(*) AS predictions,
               MIN(t.full_ts) AS first_ts, MAX(t.full_ts) AS last_ts
        FROM fact_predictions p JOIN dim_time t ON p.time_id = t.time_id
        GROUP BY p.model_version, p.machine_id ORDER BY p.machine_id
        """
    )


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def settings() -> dict[str, str]:
    """Admin thresholds: defaults overridden by the rows of app_settings."""
    values = default_settings()
    try:
        df = db.query_df("SELECT setting_key, setting_value FROM app_settings")
        values.update(dict(zip(df["setting_key"], df["setting_value"])))
    except Exception:  # noqa: BLE001 - keep the defaults if the table is missing
        pass
    return values


def save_settings(values: dict[str, str], username: str) -> None:
    """Insert or update each setting, then clear the cache."""
    db.execute_many(
        """
        INSERT INTO app_settings (setting_key, setting_value, updated_by, updated_at)
        VALUES (%s, %s, %s, NOW())
        ON CONFLICT (setting_key) DO UPDATE
        SET setting_value = EXCLUDED.setting_value,
            updated_by    = EXCLUDED.updated_by,
            updated_at    = NOW()
        """,
        [(key, str(value), username) for key, value in values.items()],
    )
    clear_caches()


# ============================================================ analytics
EPISODE_COLUMNS = ["machine_id", "start", "end", "hours", "failure_name",
                   "downtime_hrs", "cost_usd", "start_shift"]


def failure_episodes(ops: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive failed hours of the same machine into one failure event."""
    failed = ops[ops["is_failed"] == 1].sort_values(["machine_id", "full_ts"])
    if failed.empty:
        return pd.DataFrame(columns=EPISODE_COLUMNS)

    # A new event starts when the gap to the previous failed hour is not exactly 1 hour
    # (this is also true for the first row of each machine, where diff() is NaT).
    is_new_event = failed.groupby("machine_id")["full_ts"].diff() != pd.Timedelta(hours=1)
    failed = failed.assign(event_id=is_new_event.cumsum())

    events = failed.groupby("event_id").agg(
        machine_id=("machine_id", "first"),
        start=("full_ts", "min"),
        end=("full_ts", "max"),
        hours=("full_ts", "size"),
        failure_name=("failure_name", "first"),
        downtime_mins=("downtime_mins", "sum"),
        cost_usd=("estimated_cost_usd", "sum"),
        start_shift=("shift_name", "first"),
    )
    events["end"] = events["end"] + pd.Timedelta(hours=1)  # end of the last failed hour
    events["downtime_hrs"] = events["downtime_mins"] / 60
    return events.reset_index(drop=True)[EPISODE_COLUMNS]


def lead_times(preds: pd.DataFrame, episodes: pd.DataFrame, threshold: float,
               lookback_hours: int = 48) -> pd.DataFrame:
    """For each failure event, how many hours before onset did the first alert fire?

    Only predictions strictly before the onset (within `lookback_hours`) count,
    so an alert raised during the failure itself is not an early warning.
    """
    rows = []
    for event in episodes.itertuples(index=False):
        before = preds[(preds["machine_id"] == event.machine_id)
                       & (preds["full_ts"] >= event.start - pd.Timedelta(hours=lookback_hours))
                       & (preds["full_ts"] < event.start)]
        alerts = before[before["failure_probability"] >= threshold]

        if alerts.empty:
            first_alert, lead_hours = pd.NaT, np.nan
        else:
            first_alert = alerts["full_ts"].min()
            lead_hours = (event.start - first_alert).total_seconds() / 3600

        rows.append({
            "machine_id": event.machine_id,
            "failure_name": event.failure_name,
            "failure_start": event.start,
            "first_alert": first_alert,
            "lead_time_h": lead_hours,
            "detected": not alerts.empty,
            "peak_probability": before["failure_probability"].max() if not before.empty else np.nan,
        })
    return pd.DataFrame(rows)
