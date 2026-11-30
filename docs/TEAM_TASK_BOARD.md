# Team Task Board & 1-Week Sprint Schedule

## LMS Submission Deadlines & Rules
- **Monday Morning (1 day before presentation):** Submit 20-minute **Presentation Slides (PDF)** on LMS.
- **Final Submission (23:00, December 20, 2026):**
  1. Final Report (**PDF**)
  2. Presentation File (**PDF**)
  3. Application Demonstration Video, 20-30 minutes (**MP4**)
- **Mandatory Naming Rule:** Every submitted file MUST include the **Group Number** and **Student ID of every member**.

---

## Modular Task Assignments (Pick a Module & Start Immediately)

| Module | Owner | Branch Name | Deliverable ("Done" Criteria) | Target Day |
| :--- | :--- | :--- | :--- | :--- |
| **M0: Repo & Contract (Lead)** | Team Lead | `main` | Docker up (MinIO + Postgres), dummy Gold tables loaded, repo pushed to GitHub. | Day 1 |
| **M1: Data Lake Ingestion** | *Unclaimed* | `feat/m1-ingestion` | Download MetroPT-3, run `01_ingest_bronze.py`, verify MinIO `bronze/` screenshots. | Day 2 |
| **M2: Spark ETL & Benchmark** | *Unclaimed* | `feat/m2-spark-etl` | Run/refine `02_etl_bronze_to_silver_gold.py`, verify `benchmarks/storage_benchmark.json` + Postgres `fact_operations`. | Day 3 |
| **M3: Spark MLlib Model** | *Unclaimed* | `feat/m3-spark-ml` | Run/tune `03_ml_predictive_maintenance.py`, compare RF vs GBT, export `benchmarks/ml_evaluation_metrics.json` + `fact_predictions`. | Day 4 |
| **M4: Power BI Dashboard** | *Unclaimed* | `feat/m4-powerbi` | Build 4-page / 7-feature `.pbix` using `POWERBI_BLUEPRINT.md` (start Day 1 on dummy data -> refresh Day 4 on live data). | Day 4 |
| **M5: Integration, Slides & Video** | Team Lead | `main` | Merge PRs, run full end-to-end test, assemble 20-min PDF deck, report PDF, and 20-30 min chaptered MP4 demo. | Days 5-7 |
