"""Thin PostgreSQL access layer (psycopg2) returning pandas DataFrames."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd
import psycopg2
import psycopg2.extensions

from bi_app.config import APP_SCHEMA_FILES, DB_PARAMS

# NUMERIC -> float, so pandas gets real numbers instead of Decimal objects.
_DEC2FLOAT = psycopg2.extensions.new_type(
    psycopg2.extensions.DECIMAL.values,
    "DEC2FLOAT",
    lambda value, cur: float(value) if value is not None else None,
)
psycopg2.extensions.register_type(_DEC2FLOAT)


@contextmanager
def connect() -> Iterator[psycopg2.extensions.connection]:
    conn = psycopg2.connect(**DB_PARAMS, connect_timeout=5)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def query_df(sql: str, params: Any = None) -> pd.DataFrame:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def fetch_one(sql: str, params: Any = None) -> tuple | None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def execute(sql: str, params: Any = None) -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.rowcount


def execute_many(sql: str, rows: list[tuple]) -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)
        return cur.rowcount


def ping() -> tuple[bool, float, str]:
    """Return (ok, latency_ms, error_message)."""
    t0 = time.perf_counter()
    try:
        fetch_one("SELECT 1")
        return True, (time.perf_counter() - t0) * 1000, ""
    except Exception as exc:  # noqa: BLE001 — surface any driver error to the UI
        return False, 0.0, str(exc).strip()


def ensure_app_schema() -> None:
    """Idempotently create the app tables (dim_users, actions, settings).

    Postgres only runs docker-entrypoint-initdb.d scripts on an empty volume, so a
    teammate whose volume predates 02/03 would otherwise be missing these tables.
    """
    with connect() as conn, conn.cursor() as cur:
        for path in APP_SCHEMA_FILES:
            if path.exists():
                cur.execute(path.read_text(encoding="utf-8"))
