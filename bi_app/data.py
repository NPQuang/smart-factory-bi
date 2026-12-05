"""Gold-layer queries (cached) and pure-pandas analytics helpers."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from bi_app import db
from bi_app.config import (ALL_PLANTS, MACHINE_META_PATH, ROLE_ENGINEER,
                           default_settings, load_json)

TTL = 300  # seconds


def clear_caches() -> None:
    st.cache_data.clear()


def plant_group(plant_name: str) -> str:
    """'Plant North - Line A' -> 'Plant North' (matches dim_users.assigned_plant)."""
    return plant_name.split(" - ")[0].strip()


def _window(start: date, end: date) -> tuple[datetime, datetime]:
    return datetime.combine(start, datetime.min.time()), datetime.combine(end + timedelta(days=1), datetime.min.time())


# ------------------------------------------------------------------ dimensions
@st.cache_data(ttl=TTL, show_spinner=False)
def machines() -> pd.DataFrame:
    df = db.query_df("SELECT * FROM dim_machine ORDER BY machine_id")
    df["plant_group"] = df["plant_name"].map(plant_group)
    specs = {m["machine_id"]: m.get("maintenance_specs", {}) for m in (load_json(MACHINE_META_PATH) or [])}
    for key in ("oil_temp_warn_c", "oil_temp_crit_c", "dv_pressure_warn_bar"):
        df[key] = df["machine_id"].map(lambda mid, k=key: specs.get(mid, {}).get(k))
    return df


@st.cache_data(ttl=TTL, show_spinner=False)
def failure_types() -> pd.DataFrame:
    return db.query_df("SELECT * FROM dim_failure_type ORDER BY failure_type_id")


def machines_in_scope(user: dict) -> pd.DataFrame:
    df = machines()
    if user["role"] == ROLE_ENGINEER and user["assigned_plant"] != ALL_PLANTS:
        df = df[df["plant_group"] == user["assigned_plant"]]
    return df


@st.cache_data(ttl=TTL, show_spinner=False)
def time_bounds() -> tuple[datetime | None, datetime | None]:
    row = db.fetch_one(
        "SELECT MIN(t.full_ts), MAX(t.full_ts) FROM fact_operations o "
        "JOIN dim_time t ON o.time_id = t.time_id"
    )
    return (row[0], row[1]) if row else (None, None)


# ------------------------------------------------------------------ facts
@st.cache_data(ttl=TTL, show_spinner="Querying fact_operations…")
def operations(machine_ids: tuple[str, ...], start: date, end: date) -> pd.DataFrame:
    lo, hi = _window(start, end)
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
        (list(machine_ids), lo, hi),
    )
    if not df.empty:
        df["full_ts"] = pd.to_datetime(df["full_ts"])
        df["date_val"] = pd.to_datetime(df["date_val"])
    return df


@st.cache_data(ttl=TTL, show_spinner="Querying fact_predictions…")
def predictions(machine_ids: tuple[str, ...], start: datetime, end: datetime) -> pd.DataFrame:
    """Predictions in [start, end), enriched with anomaly_count, plant and failure mode."""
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
    return predictions(machine_ids, *_window(start, end))


@st.cache_data(ttl=TTL, show_spinner=False)
def maintenance_actions(machine_ids: tuple[str, ...]) -> pd.DataFrame:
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


@st.cache_data(ttl=TTL, show_spinner=False)
def users() -> pd.DataFrame:
    return db.query_df(
        "SELECT user_id, username, full_name, role, assigned_plant, created_at "
        "FROM dim_users ORDER BY user_id"
    )


@st.cache_data(ttl=60, show_spinner=False)
def table_stats() -> pd.DataFrame:
    tables = ["dim_machine", "dim_time", "dim_failure_type", "fact_operations",
              "fact_predictions", "dim_users", "fact_maintenance_actions", "app_settings"]
    rows = []
    for t in tables:
        try:
            (n,) = db.fetch_one(f"SELECT COUNT(*) FROM {t}")  # names are a fixed whitelist
            (size,) = db.fetch_one("SELECT pg_size_pretty(pg_total_relation_size(%s))", (t,))
            rows.append({"table": t, "rows": n, "size": size})
        except Exception:  # noqa: BLE001
            rows.append({"table": t, "rows": None, "size": "missing"})
    return pd.DataFrame(rows)


@st.cache_data(ttl=60, show_spinner=False)
def model_versions() -> pd.DataFrame:
    return db.query_df(
        """
        SELECT p.model_version, p.machine_id, COUNT(*) AS predictions,
               MIN(t.full_ts) AS first_ts, MAX(t.full_ts) AS last_ts
        FROM fact_predictions p JOIN dim_time t ON p.time_id = t.time_id
        GROUP BY p.model_version, p.machine_id ORDER BY p.machine_id
        """
    )


# ------------------------------------------------------------------ settings
@st.cache_data(ttl=TTL, show_spinner=False)
def settings() -> dict[str, str]:
    merged = default_settings()
    try:
        df = db.query_df("SELECT setting_key, setting_value FROM app_settings")
        merged.update(dict(zip(df["setting_key"], df["setting_value"])))
    except Exception:  # noqa: BLE001 — fall back to defaults if table is missing
        pass
    return merged


def save_settings(values: dict[str, str], username: str) -> None:
    db.execute_many(
        """
        INSERT INTO app_settings (setting_key, setting_value, updated_by, updated_at)
        VALUES (%s, %s, %s, NOW())
        ON CONFLICT (setting_key) DO UPDATE
        SET setting_value = EXCLUDED.setting_value, updated_by = EXCLUDED.updated_by,
            updated_at = NOW()
        """,
        [(k, str(v), username) for k, v in values.items()],
    )
    clear_caches()


# ------------------------------------------------------------------ analytics
def failure_episodes(ops: pd.DataFrame) -> pd.DataFrame:
    """Collapse consecutive failed hours (per machine) into failure events."""
    cols = ["machine_id", "start", "end", "hours", "failure_name", "downtime_hrs", "cost_usd", "start_shift"]
    failed = ops[ops["is_failed"] == 1].sort_values(["machine_id", "full_ts"])
    if failed.empty:
        return pd.DataFrame(columns=cols)
    gap = failed.groupby("machine_id")["full_ts"].diff() != pd.Timedelta(hours=1)
    failed = failed.assign(episode=gap.cumsum())
    ep = failed.groupby("episode").agg(
        machine_id=("machine_id", "first"),
        start=("full_ts", "min"),
        end=("full_ts", "max"),
        hours=("full_ts", "size"),
        failure_name=("failure_name", lambda s: s.mode().iat[0]),
        downtime_hrs=("downtime_mins", lambda s: s.sum() / 60.0),
        cost_usd=("estimated_cost_usd", "sum"),
        start_shift=("shift_name", "first"),
    )
    ep["end"] = ep["end"] + pd.Timedelta(hours=1)  # end of the last failed hour
    return ep.reset_index(drop=True)[cols]


def lead_times(preds: pd.DataFrame, episodes: pd.DataFrame, threshold: float,
               lookback_hours: int = 48) -> pd.DataFrame:
    """For each failure event, how early (strictly before onset) did the model first cross the threshold?"""
    rows = []
    for ep in episodes.itertuples(index=False):
        window = preds[(preds["machine_id"] == ep.machine_id)
                       & (preds["full_ts"] >= ep.start - pd.Timedelta(hours=lookback_hours))
                       & (preds["full_ts"] < ep.start)]
        alerts = window[window["failure_probability"] >= threshold]
        first = alerts["full_ts"].min() if not alerts.empty else pd.NaT
        lead = (ep.start - first).total_seconds() / 3600 if pd.notna(first) else np.nan
        rows.append({
            "machine_id": ep.machine_id, "failure_name": ep.failure_name,
            "failure_start": ep.start, "first_alert": first,
            "lead_time_h": lead, "detected": pd.notna(first),
            "peak_probability": window["failure_probability"].max() if not window.empty else np.nan,
        })
    return pd.DataFrame(rows)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
