"""
MODULE M2: Distributed PySpark ETL (Bronze -> Silver Parquet -> Gold Star Schema)
---------------------------------------------------------------------------------
What this job does:
  1. Reads 1.51M+ rows of MetroPT-3 raw CSV telemetry & JSON metadata using Spark.
  2. Performs Data Preprocessing:
       - Deduplication & null handling
       - IQR-based sensor anomaly/outlier flagging
       - Labels the 4 documented ground-truth MetroPT-3 failure intervals
  3. Writes columnar Parquet partitioned by month to Silver layer.
  4. Logs CSV vs. Parquet Storage Size & Query Speed Benchmark (for Presentation slides!).
  5. Aggregates hourly metrics and loads the PostgreSQL Gold Star Schema.

Usage:
    python spark_jobs/02_etl_bronze_to_silver_gold.py
"""

import json
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

RUSTFS_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
RUSTFS_ACCESS_KEY = os.getenv("MINIO_ROOT_USER", "minioadmin")
RUSTFS_SECRET_KEY = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")
BRONZE_BUCKET = os.getenv("MINIO_BUCKET_BRONZE", "bronze")
SILVER_BUCKET = os.getenv("MINIO_BUCKET_SILVER", "silver")

# Bronze objects written by scripts/01_ingest_bronze.py, and where we copy them locally for Spark
BRONZE_OBJECTS = {
    "sensors": "sensors/metropt3_raw.csv",
    "machines": "metadata/machine_metadata.json",
    "failures": "metadata/failure_catalog.csv",
}
BRONZE_CACHE_DIR = "data/bronze_cache"
RAW_CSV_PATH = os.path.join(BRONZE_CACHE_DIR, "metropt3_raw.csv")
MACHINES_PATH = os.path.join(BRONZE_CACHE_DIR, "machine_metadata.json")
FAILURES_PATH = os.path.join(BRONZE_CACHE_DIR, "failure_catalog.csv")

SILVER_LOCAL_DIR = "data/silver_local/metropt3_parquet"
SILVER_PREFIX = "metropt3_parquet"
BENCHMARK_OUT = "benchmarks/storage_benchmark.json"

# Documented ground-truth failure intervals in MetroPT-3 (UCI ID 791)
METROPT3_FAILURES = [
    ("2020-04-18 00:00:00", "2020-04-18 23:59:59", 1),  # Air Leak (System)
    ("2020-05-29 23:30:00", "2020-05-30 06:00:00", 1),  # Air Leak (System)
    ("2020-06-05 10:00:00", "2020-06-07 14:30:00", 1),  # Major Air Leak (System)
    ("2020-07-15 14:30:00", "2020-07-15 19:00:00", 2),  # Air Leak (Clients)
]


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, filenames in os.walk(path):
        for fn in filenames:
            if fn.endswith(".parquet"):
                total += os.path.getsize(os.path.join(root, fn))
    return total / (1024 * 1024)


def rustfs_client():
    from minio import Minio
    return Minio(RUSTFS_ENDPOINT, access_key=RUSTFS_ACCESS_KEY, secret_key=RUSTFS_SECRET_KEY, secure=False)


def extract_from_bronze(client) -> float:
    """Download the raw files from the RustFS Bronze bucket. Returns the download time in seconds."""
    if not client.bucket_exists(BRONZE_BUCKET):
        raise RuntimeError(
            f"Bucket '{BRONZE_BUCKET}' not found on {RUSTFS_ENDPOINT}. "
            "Start Docker and run scripts/01_ingest_bronze.py first."
        )
    os.makedirs(BRONZE_CACHE_DIR, exist_ok=True)
    local_paths = {"sensors": RAW_CSV_PATH, "machines": MACHINES_PATH, "failures": FAILURES_PATH}
    t0 = time.perf_counter()
    for key, object_name in BRONZE_OBJECTS.items():
        client.fget_object(BRONZE_BUCKET, object_name, local_paths[key])
        print(f"[BRONZE] s3://{BRONZE_BUCKET}/{object_name} -> {local_paths[key]}")
    return time.perf_counter() - t0


def upload_silver(client) -> tuple:
    """Upload the Silver Parquet files to the RustFS Silver bucket. Returns (file count, seconds)."""
    if not client.bucket_exists(SILVER_BUCKET):
        client.make_bucket(SILVER_BUCKET)
    # Remove the previous run so that old partitions do not stay in the bucket
    for obj in client.list_objects(SILVER_BUCKET, prefix=SILVER_PREFIX + "/", recursive=True):
        client.remove_object(SILVER_BUCKET, obj.object_name)
    t0 = time.perf_counter()
    n_files = 0
    for root, _, filenames in os.walk(SILVER_LOCAL_DIR):
        for fn in filenames:
            if fn.endswith(".crc"):
                continue  # Hadoop checksum files, not needed in the lake
            local_path = os.path.join(root, fn)
            rel = os.path.relpath(local_path, SILVER_LOCAL_DIR).replace(os.sep, "/")
            client.fput_object(SILVER_BUCKET, f"{SILVER_PREFIX}/{rel}", local_path)
            n_files += 1
    return n_files, time.perf_counter() - t0


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("SmartFactory_Bronze_to_Silver_Gold_ETL")
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def main():
    # 0. READ FROM THE BRONZE LAYER (RustFS), not from data/raw/
    client = rustfs_client()
    bronze_download_sec = extract_from_bronze(client)
    print(f"[BRONZE] Downloaded {len(BRONZE_OBJECTS)} objects in {bronze_download_sec:.2f}s")

    os.makedirs("benchmarks", exist_ok=True)
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    # 1. EXTRACT & BENCHMARK RAW CSV
    t0 = time.perf_counter()
    df_raw = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(RAW_CSV_PATH)
    )
    raw_count = df_raw.count()
    csv_read_sec = time.perf_counter() - t0
    csv_size_mb = os.path.getsize(RAW_CSV_PATH) / (1024 * 1024)
    print(f"[EXTRACT] Loaded {raw_count:,} raw rows ({csv_size_mb:.2f} MB CSV) in {csv_read_sec:.2f}s")

    for col_name in df_raw.columns:
        if col_name.startswith("_c") or col_name.lower() == "unnamed: 0":
            df_raw = df_raw.drop(col_name)

    # 2. TRANSFORM: Clean, Cast, IQR Outliers, Failure Labels
    df = (
        df_raw
        .withColumn("event_ts", F.to_timestamp("timestamp"))
        .dropna(subset=["event_ts"])
        .dropDuplicates(["event_ts"])
    )

    sensor_cols = [
        "TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
        "Oil_temperature", "Motor_current", "COMP", "LPS"
    ]
    for c in sensor_cols:
        if c in df.columns:
            df = df.withColumn(c, F.col(c).cast(DoubleType()))

    for c in ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]:
        if c in df.columns:
            _, med, _ = df.approxQuantile(c, [0.25, 0.50, 0.75], 0.01)
            df = df.fillna({c: med})

    q1_oil, q3_oil = df.approxQuantile("Oil_temperature", [0.25, 0.75], 0.01)
    upper_oil = q3_oil + 1.5 * (q3_oil - q1_oil)

    df = df.withColumn(
        "is_anomaly",
        F.when((F.col("Oil_temperature") > upper_oil) | (F.col("DV_pressure") > 0.5), 1).otherwise(0)
    )

    fail_expr = F.lit(0)
    for start_s, end_s, fid in reversed(METROPT3_FAILURES):
        fail_expr = F.when(
            (F.col("event_ts") >= F.lit(start_s)) & (F.col("event_ts") <= F.lit(end_s)),
            F.lit(fid)
        ).otherwise(fail_expr)

    df = (
        df
        .withColumn("machine_id", F.lit("APU-01"))
        .withColumn("failure_type_id", fail_expr)
        .withColumn("is_failed", F.when(F.col("failure_type_id") > 0, 1).otherwise(0))
        .withColumn("year_month", F.date_format("event_ts", "yyyy-MM"))
    )

    # 3. LOAD SILVER PARQUET & BENCHMARK VS CSV
    t_write = time.perf_counter()
    df.write.mode("overwrite").partitionBy("year_month").parquet(SILVER_LOCAL_DIR)
    parquet_write_sec = time.perf_counter() - t_write
    parquet_size_mb = dir_size_mb(SILVER_LOCAL_DIR)

    t_pq = time.perf_counter()
    pq_count = spark.read.parquet(SILVER_LOCAL_DIR).filter(F.col("is_failed") == 1).count()
    parquet_query_sec = time.perf_counter() - t_pq

    silver_files, silver_upload_sec = upload_silver(client)
    print(f"[SILVER] Uploaded {silver_files} files to s3://{SILVER_BUCKET}/{SILVER_PREFIX}/ in {silver_upload_sec:.2f}s")

    benchmark = {
        "raw_rows": raw_count,
        "csv_size_mb": round(csv_size_mb, 2),
        "parquet_size_mb": round(parquet_size_mb, 2),
        "compression_savings_pct": round((1 - parquet_size_mb / max(csv_size_mb, 0.01)) * 100, 1),
        "csv_read_sec": round(csv_read_sec, 2),
        "parquet_write_sec": round(parquet_write_sec, 2),
        "parquet_filtered_query_sec": round(parquet_query_sec, 2),
        "failed_sensor_rows": pq_count,
        "bronze_download_sec": round(bronze_download_sec, 2),
        "silver_upload_sec": round(silver_upload_sec, 2),
        "silver_files_in_rustfs": silver_files,
    }
    with open(BENCHMARK_OUT, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)
    print(f"[BENCHMARK] Saved to {BENCHMARK_OUT}:\n{json.dumps(benchmark, indent=2)}")

    # 4. AGGREGATE FOR GOLD STAR SCHEMA
    df_hourly = (
        df
        .withColumn("hour_ts", F.date_trunc("hour", F.col("event_ts")))
        .withColumn("time_id", F.date_format("hour_ts", "yyyyMMddHH").cast("bigint"))
        .groupBy("time_id", "hour_ts", "machine_id")
        .agg(
            F.max("failure_type_id").alias("failure_type_id"),
            F.count("*").alias("sample_count"),
            F.round(F.avg("TP2"), 4).alias("avg_tp2_bar"),
            F.round(F.avg("TP3"), 4).alias("avg_tp3_bar"),
            F.round(F.avg("H1"), 4).alias("avg_h1_bar"),
            F.round(F.avg("DV_pressure"), 4).alias("avg_dv_pressure_bar"),
            F.round(F.avg("Reservoirs"), 4).alias("avg_reservoirs_bar"),
            F.round(F.avg("Oil_temperature"), 4).alias("avg_oil_temp_c"),
            F.round(F.max("Oil_temperature"), 4).alias("max_oil_temp_c"),
            F.round(F.avg("Motor_current"), 4).alias("avg_motor_current_a"),
            F.round(F.avg("COMP"), 4).alias("comp_active_ratio"),
            F.sum(F.when(F.col("LPS") > 0, 1).otherwise(0)).alias("lps_alarm_count"),
            F.sum("is_anomaly").alias("anomaly_count"),
            F.max("is_failed").alias("is_failed"),
        )
        .withColumn("downtime_mins", F.when(F.col("is_failed") == 1, F.lit(45.0)).otherwise(F.lit(0.0)))
        .withColumn("availability_pct", F.round((F.lit(60.0) - F.col("downtime_mins")) / F.lit(60.0), 4))
        .withColumn("estimated_cost_usd", F.round((F.col("downtime_mins") / F.lit(60.0)) * F.lit(4500.0), 2))
    )

    gold_df_pd = df_hourly.toPandas()
    os.makedirs("data/gold_exports", exist_ok=True)
    gold_df_pd.to_csv("data/gold_exports/fact_operations_metropt3.csv", index=False)
    print(f"[GOLD] Exported {len(gold_df_pd):,} hourly rows to data/gold_exports/fact_operations_metropt3.csv")

    try:
        load_gold_to_postgres(gold_df_pd)
    except Exception as exc:
        print(f"[WARN] Skipped PostgreSQL load ({exc}). Ensure Docker Postgres is up.")

    spark.stop()


def load_gold_to_postgres(df_hourly):
    import psycopg2
    from psycopg2.extras import execute_values
    import pandas as pd

    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB", "smart_factory_dw"),
        user=os.getenv("POSTGRES_USER", "dw_admin"),
        password=os.getenv("POSTGRES_PASSWORD", "dw_password123"),
    )
    cur = conn.cursor()

    with open(MACHINES_PATH, "r", encoding="utf-8") as f:
        machines = json.load(f)
    for m in machines:
        cur.execute(
            """
            INSERT INTO dim_machine (machine_id, machine_name, machine_type, plant_name, production_line, install_year, rated_pressure_bar, downtime_cost_per_hr)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (machine_id) DO NOTHING;
            """,
            (m["machine_id"], m["machine_name"], m["machine_type"], m["plant_name"],
             m["production_line"], m["install_year"], m["rated_pressure_bar"], m["downtime_cost_per_hr"]),
        )

    fc = pd.read_csv(FAILURES_PATH)
    for _, r in fc.iterrows():
        cur.execute(
            """
            INSERT INTO dim_failure_type (failure_type_id, failure_code, failure_name, severity, avg_repair_cost, avg_preventive_cost, recommended_action)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (failure_type_id) DO NOTHING;
            """,
            tuple(r),
        )

    def get_shift(h):
        return "Morning" if 6 <= h < 14 else ("Afternoon" if 14 <= h < 22 else "Night")

    time_rows = []
    for ts in pd.to_datetime(df_hourly["hour_ts"].unique()):
        dt = ts.to_pydatetime()
        time_rows.append((
            int(dt.strftime("%Y%m%d%H")), dt, dt.date(), dt.year, dt.month,
            dt.strftime("%B"), int(dt.strftime("%W")), dt.strftime("%A"),
            dt.hour, get_shift(dt.hour)
        ))
    execute_values(
        cur,
        """
        INSERT INTO dim_time (time_id, full_ts, date_val, year_num, month_num, month_name, week_num, day_of_week, hour_of_day, shift_name)
        VALUES %s ON CONFLICT (time_id) DO NOTHING;
        """,
        time_rows,
    )

    cur.execute("DELETE FROM fact_operations WHERE machine_id = 'APU-01';")
    cols = [
        "time_id", "machine_id", "failure_type_id", "sample_count",
        "avg_tp2_bar", "avg_tp3_bar", "avg_h1_bar", "avg_dv_pressure_bar",
        "avg_reservoirs_bar", "avg_oil_temp_c", "max_oil_temp_c",
        "avg_motor_current_a", "comp_active_ratio", "lps_alarm_count",
        "anomaly_count", "is_failed", "downtime_mins", "availability_pct", "estimated_cost_usd"
    ]
    values = [tuple(r) for r in df_hourly[cols].itertuples(index=False, name=None)]
    execute_values(cur, f"INSERT INTO fact_operations ({', '.join(cols)}) VALUES %s", values, page_size=1000)

    conn.commit()
    cur.close()
    conn.close()
    print("[OK] Loaded real MetroPT-3 hourly fact_operations into PostgreSQL!")


if __name__ == "__main__":
    main()
