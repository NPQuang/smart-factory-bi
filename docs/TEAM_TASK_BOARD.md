# CO4033 — Team Task Board & Sprint Schedule

**Project:** Smart Factory Predictive Maintenance & OEE Intelligence Platform  
**Dataset:** MetroPT-3 Industrial Air Compressor Telemetry (1.51M rows)  
**Repository:** https://github.com/NPQuang/smart-factory-bi  

## 1. Team Roster & Module Ownership

| Member | Student ID | GitHub | Assigned Modules | Git Branch | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ngô Phương Quang** *(Lead)* | `2352967` | `@NPQuang` | **M3** (Spark MLlib Tuning) + **M5** (Integration, Presentation Slides PDF, Demo Video Stitching) | `feat/m3-spark-ml` | In Progress |
| **Mossab Jellouli** | `2660030` | `@M-Jel` | **M1/M2** (RustFS Bronze Ingestion, PySpark ETL & Benchmark Verification) + **Final Report (PDF)** | `feat/m1-m2-etl` | Claimed |
| **Ayoub Er Rabhi** | `2660034` | `@Ayoooub222` | **M4** (BI Web App: Streamlit + Plotly, Sign-Up/Login, 3 Roles, 7+ Interactive Features) | `feat/m4-streamlit` | In Review |

---

## 2. Sprint Deadlines

* **Code & App Freeze:** Saturday, December 5, 2026 (PRs opened against `main`)
* **Integration & Slide Assembly:** Sunday, December 6, 2026
* **Presentation Slides (PDF) Due on LMS:** Monday morning, December 7, 2026
* **In-Class Presentation (20 mins):** Tuesday, December 8, 2026
* **Final LMS Submission (Report PDF + Slides PDF + 20–30 min MP4 Demo Video):** Sunday, December 20, 2026 at 23:00 *(Must include Group Number and all 3 Student IDs)*

---

## 3. Module Acceptance Criteria ("Definition of Done")

### M1 & M2 — Data Lake, ETL & Final Report (`@M-Jel`)
- [ ] Verify `scripts/01_ingest_bronze.py` uploads raw MetroPT-3 CSV + JSON/CSV metadata to RustFS (`localhost:9001`).
- [ ] Verify `spark_jobs/02_etl_bronze_to_silver_gold.py` produces Silver Parquet files, `benchmarks/storage_benchmark.json`, and populates PostgreSQL `fact_operations`.
- [ ] Capture screenshots of RustFS console, Star Schema ERD, and CSV-vs-Parquet benchmark results.
- [ ] Lead the **Final Report (PDF)** (CRISP-DM lifecycle, architecture justification, preprocessing, ETL/ML results, and BI insights).

### M3 — Spark MLlib Predictive Maintenance (`@NPQuang`)
- [ ] Patch `spark_jobs/03_ml_predictive_maintenance.py`: adjust chronological split to `0.55` (so Test evaluates on the June 5–7 Air Leak), add 6h delta features to neutralize summer temperature drift, and compare Random Forest vs. GBT.
- [ ] Log ROC-AUC, PR-AUC, Positive-Class Precision/Recall, and Top Feature Importances to `benchmarks/ml_evaluation_metrics.json`.
- [ ] Populate PostgreSQL `fact_predictions` with calibrated risk tiers (`Low`, `Medium`, `High`, `Critical`).

### M4 — BI Web App: Streamlit + Plotly (`@Ayoooub222`)
- [x] Build `app.py` (or modular `app/` folder) connected directly to PostgreSQL `smart_factory_dw`.
- [x] Implement **Sign-Up / Login** backed by `dim_users` (`bcrypt` password hashing) with **3 Role-Based Views**:
  - **Admin:** All pages + System/Pipeline Health & User/Threshold Admin Panel.
  - **Plant Executive:** Executive Overview (Page 1) + What-If ROI Simulator (Page 4), all plants.
  - **Maintenance Engineer:** Root-Cause Telemetry (Page 2) + ML Risk Monitor (Page 3) + Prescriptive Queue (Page 4, scoped to assigned plant with working "Schedule Inspection" write-back to `fact_maintenance_actions`).
- [x] Deliver **7+ interactive Plotly features** with modern dark/clean industrial UI/UX (see `docs/AI_CONTEXT_BRIEF.md`).

### M5 — Integration, Slides & Demo Video (`@NPQuang`)
- [ ] Merge all PRs, run end-to-end verification (`01` → `02` → `03` → `streamlit run app.py`).
- [ ] Build and submit the **Presentation Slides (PDF)** by Monday morning, Dec 7.
- [ ] Stitch each member's recorded chapter into the final 20–30 min MP4 demo video.