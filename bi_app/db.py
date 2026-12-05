"""Small helpers around psycopg2 to talk to the PostgreSQL warehouse.

Every helper opens a short-lived connection, commits on success and rolls back on error.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd
import psycopg2
import psycopg2.extensions

from bi_app.config import APP_SCHEMA_FILES, DB_PARAMS

# Read PostgreSQL NUMERIC columns as Python floats (instead of Decimal) so pandas can do maths on them.
NUMERIC_AS_FLOAT = psycopg2.extensions.new_type(
    psycopg2.extensions.DECIMAL.values,
    "NUMERIC_AS_FLOAT",
    lambda value, cur: float(value) if value is not None else None,
)
psycopg2.extensions.register_type(NUMERIC_AS_FLOAT)


@contextmanager
def connect() -> Iterator[psycopg2.extensions.connection]:
    """Open a connection; commit if the block succeeds, roll back if it raises."""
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
    """Run a SELECT and return the rows as a DataFrame."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [col.name for col in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=columns)


def fetch_one(sql: str, params: Any = None) -> tuple | None:
    """Run a query and return its first row (or None)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def execute(sql: str, params: Any = None) -> int:
    """Run one INSERT / UPDATE / DELETE and return the number of affected rows."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.rowcount


def execute_many(sql: str, rows: list[tuple]) -> int:
    """Run the same statement once per row of values."""
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(sql, rows)
        return cur.rowcount


def ping() -> tuple[bool, float, str]:
    """Check the database. Returns (ok, round-trip time in ms, error message)."""
    started = time.perf_counter()
    try:
        fetch_one("SELECT 1")
        return True, (time.perf_counter() - started) * 1000, ""
    except Exception as exc:  # noqa: BLE001 - show any driver error on the help page
        return False, 0.0, str(exc).strip()


def ensure_app_schema() -> None:
    """Create the app tables if they are missing (the SQL uses CREATE TABLE IF NOT EXISTS).

    Docker only runs the scripts in docker-entrypoint-initdb.d on an empty volume,
    so a teammate with an older volume would otherwise miss dim_users or app_settings.
    """
    with connect() as conn, conn.cursor() as cur:
        for path in APP_SCHEMA_FILES:
            if path.exists():
                cur.execute(path.read_text(encoding="utf-8"))
