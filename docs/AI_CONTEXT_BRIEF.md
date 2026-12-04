# AI Context Archive — Smart Factory Predictive Maintenance & OEE Platform (CO4033)

> **For Teammates:** Paste this file into your AI coding/writing assistant (Gemini, ChatGPT, Claude, etc.) so it has our exact stack, database schema, verified benchmark numbers, and rubric targets without guessing.

---

## 1. Project Identity & Rubric Targets
- **Course:** Big Data Analytics and Business Intelligence (CO4033)
- **Goal:** Level 5 score (8.5–10) across Big Data Storage & Processing (4.5/10 + Architecture Bonus) and BI Application/Dashboard (3/10, requires modern GUI + >6 interactive features).
- **Dataset:** UCI MetroPT-3 Industrial Air Compressor Telemetry (`MetroPT3(AirCompressor).csv`, 1,516,948 rows, 15 sensors, Feb–Sep 2020) paired with custom `data/metadata/machine_metadata.json` and `data/metadata/failure_catalog.csv`.
- **Signature Demo Scenario:** Catching the real **June 5 (10:00) – June 7 (14:30) Pneumatic System Air Leak** on `APU-01` 12 hours ahead of failure, allowing a $400 planned inspection instead of $3,800–$5,100/hr unplanned downtime.

---

## 2. Tech Stack (Synced)
- **Bronze Data Lake:** RustFS (`rustfs/rustfs:latest`, S3-compatible on port `9000`, Web Console on `9001`). *Note: `scripts/01_ingest_bronze.py` intentionally uses the `minio` Python SDK because RustFS implements the S3 API.*
- **Silver & ML Processing:** Local PySpark (`pyspark>=4.2.0`, `local[*]`) with `pandas<3.0.0`. No Docker Spark cluster required.
- **Gold Data Warehouse:** PostgreSQL 16 (`postgres:16-alpine` on port `5432`, DB: `smart_factory_dw`, User: `dw_admin`, Password: `dw_password123`).
- **BI Web Application (M4):** Python **Streamlit + Plotly + bcrypt** connected directly to PostgreSQL via `psycopg2`.

---

## 3. Verified Real Benchmark Numbers (`benchmarks/storage_benchmark.json`)
Use these exact numbers in the Report, Slides, and Admin Panel:
- **Raw Dataset:** `1,516,948` sensor rows (`208.19 MB` CSV), `29,960` failure-interval rows.
- **Silver Layer (Month-Partitioned Parquet):** `40.15 MB` (**80.7% storage reduction / 5.19× smaller**).
- **Query Speed:** `4.38s` raw CSV read vs. `0.62s` filtered Parquet query (**7.06× faster**).
- **Gold Layer:** `4,416` hourly aggregated rows for `APU-01` loaded into PostgreSQL.

---

## 4. PostgreSQL Gold Star Schema + App Tables
Connection defaults: `localhost:5432`, DB `smart_factory_dw`, user `dw_admin`, pass `dw_password123`.

- **Star Schema (`sql_warehouse/01_init_star_schema.sql`):**
  - `dim_machine`: machine metadata (`machine_id`, `plant_location`, `line_name`, `hourly_downtime_cost_usd`, etc.)
  - `dim_time`: hourly calendar/shift dimension (`time_id`, `timestamp_hour`, `date`, `hour`, `shift`, `year_month`, etc.)
  - `dim_failure_type`: failure catalog (`failure_type_id`, `failure_name`, `severity`, `recommended_action`, etc.)
  - `fact_operations`: hourly sensor KPIs & ground-truth failures (`avg_tp2_bar`, `avg_tp3_bar`, `avg_dv_pressure_bar`, `avg_oil_temp_c`, `max_oil_temp_c`, `comp_active_ratio`, `anomaly_count`, `is_failed`, etc.)
  - `fact_predictions`: Spark MLlib 12h-ahead risk scores (`machine_id`, `time_id`, `failure_probability`, `risk_tier`, `estimated_loss_usd`, `model_version`)
- **App Auth & Write-Back (`sql_warehouse/02_init_auth_and_actions.sql`):**
  - `dim_users`: `user_id`, `username`, `full_name`, `password_hash`, `role` (`Admin`, `Plant Executive`, `Maintenance Engineer`), `assigned_plant`, `created_at`
  - `fact_maintenance_actions`: `action_id`, `machine_id`, `scheduled_by`, `recommended_action`, `status`, `estimated_cost_usd`, `created_at`

---

## 5. Required 7+ BI Features for Module M4 (Streamlit + Plotly)
Map the 4 pages to the 4 stages of Big Data Analytics, gated by 3 roles:
1. **Page 1 — Executive Overview (*Descriptive*):**
   - **Feature 1:** Executive KPI Scorecard (Fleet Availability %, Total Failures, MTBF, Total Unplanned Downtime Cost $) with Plant/Shift/Date filters.
   - **Feature 2:** Failure Mode Pareto Chart (80/20 root-cause cost breakdown).
2. **Page 2 — Root-Cause Telemetry (*Diagnostic*):**
   - **Feature 3:** Interactive Multi-Sensor Time-Series & Anomaly Drill-Down (`Oil_temperature`, `DV_pressure`, `TP3`, with failure window shading—highlighting June 5–7).
   - **Feature 4:** Healthy vs. Failed Diagnostic Scatter Plot (`Oil Temp` vs. `DV Pressure` / `TP2`).
3. **Page 3 — ML Risk Monitor (*Predictive*):**
   - **Feature 5:** Predictive Risk Matrix (Plotly bubble chart: ML Failure Probability vs. Estimated Financial Loss $, colored by `risk_tier`) + Top Feature Importance bar chart from `benchmarks/ml_evaluation_metrics.json`.
4. **Page 4 — Action & ROI Planner (*Prescriptive*):**
   - **Feature 6:** Prescriptive Maintenance Queue (Priority-ranked list of High/Critical machines with recommended technician actions + working **"Schedule Inspection"** button that writes to `fact_maintenance_actions`).
   - **Feature 7:** Interactive What-If ROI Simulator (Sliders for Preventive Inspection Cost $ vs. Unplanned Downtime Cost $/hr showing projected annual savings).
5. **Admin Panel (Admin Role Only — Bonus Feature 8):**
   - User role management table (`dim_users`), live PostgreSQL row counts, and CSV-vs-Parquet storage benchmark summary (`benchmarks/storage_benchmark.json`).

---

## 6. Known Local Setup Notes
- **Windows PySpark Parquet Fix:** Windows users need `C:\hadoop\bin\winutils.exe` and `hadoop.dll` with `HADOOP_HOME=C:\hadoop` set to write Parquet files.
- **Pandas Compatibility:** Keep `pandas<3.0.0` (already pinned in `requirements.txt`) to avoid PySpark `toPandas()` issues.
- **Day-1 Dummy Data:** Run `python scripts/00_generate_dummy_gold.py` to populate multi-machine data (`APU-01`–`APU-04`) immediately if MetroPT-3 isn't downloaded yet.