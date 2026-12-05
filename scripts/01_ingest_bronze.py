"""
MODULE M1: Data Lake Ingestion (Local Raw -> RustFS Bronze Bucket)
-----------------------------------------------------------------
Uploads:
  1. MetroPT-3 raw sensor CSV (structured, 1.51M+ rows)
  2. machine_metadata.json (semi-structured JSON -> demonstrates Big Data Variety)
  3. failure_catalog.csv (reference lookup table)

Usage:
    python scripts/01_ingest_bronze.py
"""

import os
import time
from minio import Minio

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ROOT_USER", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_ROOT_PASSWORD", "minioadmin123")
BRONZE_BUCKET = os.getenv("MINIO_BUCKET_BRONZE", "bronze")
RAW_CSV_PATH = os.getenv("RAW_CSV_PATH", "data/raw/MetroPT3(AirCompressor).csv")


def main():
    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,
    )

    if not client.bucket_exists(BRONZE_BUCKET):
        client.make_bucket(BRONZE_BUCKET)
        print(f"[INFO] Created bucket '{BRONZE_BUCKET}'")

    files_to_upload = [
        (RAW_CSV_PATH, "sensors/metropt3_raw.csv"),
        ("data/metadata/machine_metadata.json", "metadata/machine_metadata.json"),
        ("data/metadata/failure_catalog.csv", "metadata/failure_catalog.csv"),
    ]

    print(f"=== Ingesting Raw Files into RustFS ({MINIO_ENDPOINT}/{BRONZE_BUCKET}) ===")
    for local_path, object_name in files_to_upload:
        if not os.path.exists(local_path):
            print(f"[MISSING] {local_path}")
            if "MetroPT3" in local_path:
                print("          Download MetroPT-3 from UCI ML Repository (ID 791) and place it in data/raw/")
            continue

        size_mb = os.path.getsize(local_path) / (1024 * 1024)
        t0 = time.perf_counter()
        client.fput_object(BRONZE_BUCKET, object_name, local_path)
        elapsed = time.perf_counter() - t0
        print(f"[UPLOADED] {local_path} -> s3://{BRONZE_BUCKET}/{object_name} ({size_mb:.2f} MB in {elapsed:.2f}s)")

    print("\n=== Current Objects in Bronze Bucket ===")
    for obj in client.list_objects(BRONZE_BUCKET, recursive=True):
        print(f"  - {obj.object_name} ({obj.size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
