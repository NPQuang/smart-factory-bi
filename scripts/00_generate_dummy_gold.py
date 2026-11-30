"""
Day-1 Parallelism Script: Populate Dummy Gold Tables
----------------------------------------------------
Generates realistic MetroPT-3-shaped hourly operational & ML prediction records
(including the documented June 5-7 Air Leak event) and loads them into:
  1. PostgreSQL Gold Star Schema (if running)
  2. CSV copies in data/dummy_gold/ (so Power BI work can start immediately!)

Usage:
    python scripts/00_generate_dummy_gold.py
    python scripts/00_generate_dummy_gold.py --csv-only
"""

import argparse
import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

OUTPUT_DIR = "data/dummy_gold"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_shift(hour: int) -> str:
    if 6 <= hour < 14:
        return "Morning"
    elif 14 <= hour < 22:
        return "Afternoon"
    return "Night"


def generate_dummy_data(num_days: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)

    with open("data/metadata/machine_metadata.json", "r", encoding="utf-8") as f:
        machines_raw = json.load(f)

    dim_machine = pd.DataFrame([
        {
            "machine_id": m["machine_id"],
            "machine_name": m["machine_name"],
            "machine_type": m["machine_type"],
            "plant_name": m["plant_name"],
            "production_line": m["production_line"],
            "install_year": m["install_year"],
            "rated_pressure_bar": m["rated_pressure_bar"],
            "downtime_cost_per_hr": m["downtime_cost_per_hr"],
        }
        for m in machines_raw
    ])

    dim_failure_type = pd.read_csv("data/metadata/failure_catalog.csv")

    start_dt = datetime(2020, 5, 15, 0, 0, 0)
    hours = [start_dt + timedelta(hours=i) for i in range(num_days * 24)]

    dim_time = pd.DataFrame([
        {
            "time_id": int(dt.strftime("%Y%m%d%H")),
            "full_ts": dt,
            "date_val": dt.date(),
            "year_num": dt.year,
            "month_num": dt.month,
            "month_name": dt.strftime("%B"),
            "week_num": int(dt.strftime("%W")),
            "day_of_week": dt.strftime("%A"),
            "hour_of_day": dt.hour,
            "shift_name": get_shift(dt.hour),
        }
        for dt in hours
    ])

    ops_rows = []
    pred_rows = []

    cost_lookup = dict(zip(dim_machine["machine_id"], dim_machine["downtime_cost_per_hr"]))
    repair_lookup = dict(zip(dim_failure_type["failure_type_id"], dim_failure_type["avg_repair_cost"]))

    for _, m in dim_machine.iterrows():
        mid = m["machine_id"]
        for dt in hours:
            tid = int(dt.strftime("%Y%m%d%H"))

            is_june_leak = (
                mid == "APU-01"
                and datetime(2020, 6, 5, 10, 0) <= dt <= datetime(2020, 6, 7, 14, 0)
            )
            is_pre_leak = (
                mid == "APU-01"
                and datetime(2020, 6, 4, 22, 0) <= dt < datetime(2020, 6, 5, 10, 0)
            )
            is_apu3_oil = (
                mid == "APU-03"
                and datetime(2020, 5, 29, 23, 0) <= dt <= datetime(2020, 5, 30, 8, 0)
            )
            is_apu2_client = (
                mid == "APU-02"
                and datetime(2020, 6, 10, 8, 0) <= dt <= datetime(2020, 6, 10, 18, 0)
            )
            is_apu4_valve = (
                mid == "APU-04"
                and datetime(2020, 6, 12, 14, 0) <= dt <= datetime(2020, 6, 12, 20, 0)
            )

            tp2 = float(rng.normal(1.2, 0.3))
            tp3 = float(rng.normal(9.1, 0.25))
            h1 = float(rng.normal(7.8, 0.4))
            dv_p = float(max(0.0, rng.normal(0.05, 0.04)))
            res = float(rng.normal(9.05, 0.22))
            oil_t = float(rng.normal(62.5, 2.5))
            motor_a = float(rng.normal(2.1, 0.5))
            comp_ratio = float(np.clip(rng.normal(0.82, 0.06), 0.1, 1.0))
            lps_alarms = 0
            anomalies = int(rng.poisson(0.5))
            fail_id = 0
            is_failed = 0
            downtime_mins = 0.0
            prob = float(np.clip(rng.beta(1.5, 18), 0.01, 0.28))
            pred_fail_id = 0

            if is_pre_leak:
                oil_t += float(rng.uniform(7.5, 12.0))
                dv_p += float(rng.uniform(0.6, 1.4))
                comp_ratio = float(np.clip(rng.normal(0.55, 0.08), 0.1, 0.9))
                anomalies = int(rng.integers(12, 35))
                prob = float(np.clip(rng.uniform(0.68, 0.91), 0.0, 0.99))
                pred_fail_id = 1
            elif is_june_leak:
                tp2 = float(rng.normal(8.4, 0.5))
                tp3 = float(rng.normal(7.1, 0.6))
                dv_p = float(rng.normal(1.9, 0.35))
                oil_t = float(rng.normal(76.5, 2.2))
                motor_a = float(rng.normal(5.8, 0.4))
                lps_alarms = int(rng.integers(3, 12))
                anomalies = int(rng.integers(40, 110))
                fail_id = 1
                is_failed = 1
                downtime_mins = float(rng.uniform(25.0, 55.0))
                prob = float(rng.uniform(0.88, 0.99))
                pred_fail_id = 1
            elif is_apu3_oil:
                oil_t = float(rng.normal(82.0, 2.5))
                motor_a = float(rng.normal(6.3, 0.5))
                anomalies = int(rng.integers(30, 80))
                fail_id = 3
                is_failed = 1
                downtime_mins = float(rng.uniform(35.0, 60.0))
                prob = float(rng.uniform(0.82, 0.97))
                pred_fail_id = 3
            elif is_apu2_client:
                dv_p = float(rng.normal(1.4, 0.3))
                tp3 = float(rng.normal(7.6, 0.4))
                lps_alarms = int(rng.integers(1, 6))
                anomalies = int(rng.integers(20, 60))
                fail_id = 2
                is_failed = 1
                downtime_mins = float(rng.uniform(15.0, 40.0))
                prob = float(rng.uniform(0.75, 0.93))
                pred_fail_id = 2
            elif is_apu4_valve:
                comp_ratio = float(rng.uniform(0.30, 0.50))
                anomalies = int(rng.integers(15, 40))
                fail_id = 4
                is_failed = 1
                downtime_mins = float(rng.uniform(10.0, 25.0))
                prob = float(rng.uniform(0.65, 0.85))
                pred_fail_id = 4

            availability = round(max(0.0, (60.0 - downtime_mins) / 60.0), 4)
            est_cost = round((downtime_mins / 60.0) * cost_lookup[mid], 2)

            if prob >= 0.80:
                tier = "Critical"
            elif prob >= 0.60:
                tier = "High"
            elif prob >= 0.35:
                tier = "Medium"
            else:
                tier = "Low"

            est_loss = round(prob * (4.0 * cost_lookup[mid] + repair_lookup.get(pred_fail_id, 2500.0)), 2)

            ops_rows.append({
                "time_id": tid,
                "machine_id": mid,
                "failure_type_id": fail_id,
                "sample_count": 360,
                "avg_tp2_bar": round(tp2, 4),
                "avg_tp3_bar": round(tp3, 4),
                "avg_h1_bar": round(h1, 4),
                "avg_dv_pressure_bar": round(dv_p, 4),
                "avg_reservoirs_bar": round(res, 4),
                "avg_oil_temp_c": round(oil_t, 4),
                "max_oil_temp_c": round(oil_t + float(rng.uniform(1.0, 3.5)), 4),
                "avg_motor_current_a": round(motor_a, 4),
                "comp_active_ratio": round(comp_ratio, 4),
                "lps_alarm_count": lps_alarms,
                "anomaly_count": anomalies,
                "is_failed": is_failed,
                "downtime_mins": round(downtime_mins, 2),
                "availability_pct": availability,
                "estimated_cost_usd": est_cost,
            })

            pred_rows.append({
                "time_id": tid,
                "machine_id": mid,
                "predicted_failure_id": pred_fail_id,
                "failure_probability": round(prob, 4),
                "risk_tier": tier,
                "actual_failed_next_12h": 1 if (is_pre_leak or is_failed) else 0,
                "estimated_loss_usd": est_loss,
                "model_version": "Dummy_Contract_v0",
            })

    fact_operations = pd.DataFrame(ops_rows)
    fact_predictions = pd.DataFrame(pred_rows)

    dim_machine.to_csv(f"{OUTPUT_DIR}/dim_machine.csv", index=False)
    dim_time.to_csv(f"{OUTPUT_DIR}/dim_time.csv", index=False)
    dim_failure_type.to_csv(f"{OUTPUT_DIR}/dim_failure_type.csv", index=False)
    fact_operations.to_csv(f"{OUTPUT_DIR}/fact_operations.csv", index=False)
    fact_predictions.to_csv(f"{OUTPUT_DIR}/fact_predictions.csv", index=False)

    print(f"[OK] Saved dummy Gold CSVs to {OUTPUT_DIR}/")
    print(f"     dim_machine: {len(dim_machine)} rows")
    print(f"     dim_time: {len(dim_time)} rows")
    print(f"     dim_failure_type: {len(dim_failure_type)} rows")
    print(f"     fact_operations: {len(fact_operations)} rows")
    print(f"     fact_predictions: {len(fact_predictions)} rows")

    return dim_machine, dim_time, dim_failure_type, fact_operations, fact_predictions


def load_to_postgres(dim_machine, dim_time, dim_failure_type, fact_operations, fact_predictions):
    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "smart_factory_dw"),
        user=os.getenv("POSTGRES_USER", "dw_admin"),
        password=os.getenv("POSTGRES_PASSWORD", "dw_password123"),
    )
    cur = conn.cursor()
    cur.execute("TRUNCATE TABLE fact_predictions, fact_operations, dim_time, dim_machine, dim_failure_type RESTART IDENTITY CASCADE;")

    def bulk_insert(df: pd.DataFrame, table: str):
        cols = list(df.columns)
        query = f"INSERT INTO {table} ({', '.join(cols)}) VALUES %s"
        values = [tuple(row) for row in df.itertuples(index=False, name=None)]
        execute_values(cur, query, values, page_size=1000)

    bulk_insert(dim_machine, "dim_machine")
    bulk_insert(dim_time, "dim_time")
    bulk_insert(dim_failure_type, "dim_failure_type")
    bulk_insert(fact_operations, "fact_operations")
    bulk_insert(fact_predictions, "fact_predictions")

    conn.commit()
    cur.close()
    conn.close()
    print("[OK] Successfully populated PostgreSQL Gold Star Schema!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-only", action="store_true", help="Only export CSVs without connecting to PostgreSQL")
    args = parser.parse_args()

    tables = generate_dummy_data()
    if not args.csv_only:
        try:
            load_to_postgres(*tables)
        except Exception as exc:
            print(f"[WARN] Could not load PostgreSQL ({exc}).")
            print("       Start Docker first (`docker compose -f docker/docker-compose.yml up -d`) or use CSVs in data/dummy_gold/.")
