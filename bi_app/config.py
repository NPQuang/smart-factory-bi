"""App settings in one place: database connection, file paths, roles and constants."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional at runtime
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DB_PARAMS = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "dbname": os.getenv("POSTGRES_DB", "smart_factory_dw"),
    "user": os.getenv("POSTGRES_USER", "dw_admin"),
    "password": os.getenv("POSTGRES_PASSWORD", "dw_password123"),
}

SQL_DIR = ROOT / "sql_warehouse"
APP_SCHEMA_FILES = (
    SQL_DIR / "02_init_auth_and_actions.sql",
    SQL_DIR / "03_init_app_settings.sql",
)
BENCHMARK_PATH = ROOT / "benchmarks" / "storage_benchmark.json"
ML_METRICS_PATH = ROOT / "benchmarks" / "ml_evaluation_metrics.json"
MACHINE_META_PATH = ROOT / "data" / "metadata" / "machine_metadata.json"

# ---------------------------------------------------------------- roles
ROLE_ADMIN = "Admin"
ROLE_EXEC = "Plant Executive"
ROLE_ENGINEER = "Maintenance Engineer"
ROLES = (ROLE_ADMIN, ROLE_EXEC, ROLE_ENGINEER)
# Self-service sign-up never grants Admin; an Admin promotes users in the Admin panel.
SIGNUP_ROLES = (ROLE_EXEC, ROLE_ENGINEER)
ALL_PLANTS = "All"

DEMO_USERS = (
    ("admin", "System Administrator", "admin123", ROLE_ADMIN, ALL_PLANTS),
    ("exec", "Plant Executive (Demo)", "exec123", ROLE_EXEC, ALL_PLANTS),
    ("engineer", "Maintenance Engineer (Demo)", "eng123", ROLE_ENGINEER, "Plant North"),
)

# ---------------------------------------------------------------- domain
SHIFTS = ("Morning", "Afternoon", "Night")
RISK_TIERS = ("Low", "Medium", "High", "Critical")
ACTION_STATUSES = ("Scheduled", "In Progress", "Completed")

# The documented MetroPT-3 air leak used in the demo (see docs/AI_CONTEXT_BRIEF.md)
SIGNATURE_MACHINE = "APU-01"
SIGNATURE_START = datetime(2020, 6, 5, 10, 0)
SIGNATURE_END = datetime(2020, 6, 7, 14, 30)

# Sensor column -> (display name, unit)
SENSORS = {
    "avg_oil_temp_c": ("Oil temperature", "°C"),
    "avg_dv_pressure_bar": ("DV pressure", "bar"),
    "avg_tp3_bar": ("TP3 pressure", "bar"),
    "avg_tp2_bar": ("TP2 pressure", "bar"),
    "avg_h1_bar": ("H1 pressure", "bar"),
    "avg_reservoirs_bar": ("Reservoirs pressure", "bar"),
    "avg_motor_current_a": ("Motor current", "A"),
    "comp_active_ratio": ("Compressor active ratio", "ratio"),
}


def load_json(path: Path) -> dict | list | None:
    """Read a JSON file; return None if it is missing or invalid."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def default_settings() -> dict[str, str]:
    """Default Admin thresholds. The alert threshold comes from the M3 model metrics file."""
    metrics = load_json(ML_METRICS_PATH) or {}
    return {
        "alert_threshold": str(metrics.get("alert_threshold", 0.6)),
        "queue_lookback_hours": "12",
        "inspection_cost_usd": "400",
        "queue_min_tier": "High",
    }
