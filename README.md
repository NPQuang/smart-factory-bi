# Smart Factory Predictive Maintenance & OEE Intelligence Platform

> **Course:** Big Data Analytics and Business Intelligence (CO4033)  
> **Domain:** Industrial IoT / Smart Manufacturing  
> **Dataset:** MetroPT-3 Air Compressor Sensor Telemetry (1.51M+ rows, UCI ML Repository)

---

## Architecture Overview (Medallion Lakehouse + Star Schema)

```text
[MetroPT-3 CSV (1.51M rows) + JSON Metadata]
                 │  scripts/01_ingest_bronze.py
                 ▼
      [RustFS Data Lake: bronze/]       <-- Raw immutable storage (Volume + Variety)
                 │  spark_jobs/02_etl_bronze_to_silver_gold.py
                 ▼
      [RustFS: silver/ Parquet]         <-- Cleaned, IQR-flagged, columnar Parquet
                 │  spark_jobs/03_ml_predictive_maintenance.py
                 ▼
   [PostgreSQL Gold Star Schema]        <-- dim_machine, dim_time, dim_failure_type,
                 │                          fact_operations, fact_predictions
                 ▼
 [Streamlit + Plotly Web App (7+ Features)] <-- Descriptive -> Diagnostic -> Predictive -> Prescriptive
  [Streamlit BI Web App (8 Features)]   <-- Descriptive -> Diagnostic -> Predictive -> Prescriptive
                                            (bcrypt login, 3 roles, write-back) — `streamlit run app.py`
```

---

## Quick Start (First-Time Setup)

### 1. Environment & Docker Infrastructure
```bash
# 1. Copy environment variables
cp .env.example .env

# 2. Start RustFS (Data Lake) and PostgreSQL (Gold Data Warehouse)
docker compose -f docker/docker-compose.yml up -d

# Verify services:
# - RustFS Console: http://localhost:9001 (user: minioadmin / pass: minioadmin123)
# - PostgreSQL DW: localhost:5432 (db: smart_factory_dw / user: dw_admin)
```

### 2. Python Virtual Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Populate Dummy Gold Data (Unblocks the BI app on Day 1!)
```bash
python scripts/00_generate_dummy_gold.py
```

### 4. Run the Full Big Data Pipeline (Once MetroPT-3 CSV is in `data/raw/`)
1. Download **MetroPT-3 Dataset** from UCI ML Repository (`https://archive.ics.uci.edu/dataset/791/metropt+3+dataset`).
2. Place `MetroPT3(AirCompressor).csv` inside `data/raw/`.
3. Execute modules in sequence:
```bash
python scripts/01_ingest_bronze.py
python spark_jobs/02_etl_bronze_to_silver_gold.py
python spark_jobs/03_ml_predictive_maintenance.py
```

### 5. Launch the BI Web App (Module M4)
```bash
streamlit run app.py   # http://localhost:8501 — demo logins: admin/admin123, exec/exec123, engineer/eng123
```
See `docs/M4_BI_WEB_APP.md` for roles, features and the demo script.

---

## Repository Structure
```text
├── docker/
│   └── docker-compose.yml           # RustFS + Postgres
├── data/
│   ├── raw/                         # Place MetroPT3(AirCompressor).csv here (gitignored)
│   ├── metadata/                    # machine_metadata.json & failure_catalog.csv
│   └── dummy_gold/                  # Day-1 dummy Gold CSVs for the BI app
├── sql_warehouse/
│   └── 01_init_star_schema.sql      # Gold Star Schema DDL + BI Views (auto-runs in Postgres)
├── scripts/
│   ├── 00_generate_dummy_gold.py    # Populates dummy Gold data into Postgres + CSVs
│   └── 01_ingest_bronze.py          # Module M1: Uploads raw files to RustFS Bronze
├── spark_jobs/
│   ├── 02_etl_bronze_to_silver_gold.py  # Module M2: PySpark ETL + Parquet benchmark
│   └── 03_ml_predictive_maintenance.py  # Module M3: PySpark MLlib Random Forest
├── app.py                           # Module M4: Streamlit BI Web App entry point
├── bi_app/                          # Module M4: auth, data access, theme, role-gated views
├── dashboard/
│   └── POWERBI_BLUEPRINT.md         # Legacy Power BI blueprint (superseded by the Streamlit app)
└── docs/
    └── TEAM_TASK_BOARD.md           # Sprint schedule & module ownership
```
