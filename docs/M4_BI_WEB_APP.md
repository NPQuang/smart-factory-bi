# M4 — BI Web App (Streamlit + Plotly)

Owner: Ayoub Er Rabhi (`2660034`, `@Ayoooub222`) · Branch: `feat/m4-streamlit`

## Run it

```bash
docker compose -f docker/docker-compose.yml up -d     # RustFS + PostgreSQL
pip install -r requirements.txt
python scripts/00_generate_dummy_gold.py              # or the real 01 -> 02 -> 03 pipeline
streamlit run app.py                                  # http://localhost:8501
```

On first launch the app creates its own tables if they are missing (`dim_users`,
`fact_maintenance_actions`, `app_settings`; Postgres only runs `docker-entrypoint-initdb.d`
on an empty volume) and seeds three demo accounts when `dim_users` is empty:

| Username | Password | Role | Plant scope |
|---|---|---|---|
| `admin` | `admin123` | Admin | All |
| `exec` | `exec123` | Plant Executive | All |
| `engineer` | `eng123` | Maintenance Engineer | Plant North |

Self-service **Sign up** offers Plant Executive / Maintenance Engineer only; Admins promote
users from the Admin Panel. Passwords are hashed with `bcrypt` (never stored in clear).

## Role-based views

| Page (analytics stage) | Admin | Plant Executive | Maintenance Engineer |
|---|:-:|:-:|:-:|
| 1 · Executive Overview (Descriptive) | ✅ | ✅ | — |
| 2 · Root-Cause Telemetry (Diagnostic) | ✅ | — | ✅ (own plant) |
| 3 · ML Risk Monitor (Predictive) | ✅ | — | ✅ (own plant) |
| 4 · Action & ROI Planner (Prescriptive) | queue + ROI | ROI simulator | queue + write-back (own plant) |
| Admin Panel | ✅ | — | — |

An engineer assigned to `Plant North` only ever queries machines whose `dim_machine.plant_name`
starts with `Plant North` (APU-01, APU-02); status updates are also restricted to those machines in SQL.

## Feature list (rubric: > 6 interactive features)

| # | Feature | Where | Interaction |
|---|---|---|---|
| F1 | Executive KPI scorecard — availability, failure events, MTBF, downtime cost, High/Critical alerts | Page 1 | Global Plant / Machine / Date / Shift filters (sidebar) |
| F2 | Failure-mode Pareto (cost bars + cumulative % panel, 80 % line) | Page 1 | Hover, zoom, follows filters |
| F3 | Multi-sensor drill-down: small multiples on a shared time axis, failure-window shading, machine-spec warn/crit limits, anomaly bars | Page 2 | Machine, sensor multiselect, window picker, linked zoom |
| F4 | Healthy vs. failed diagnostic scatter (oil temp vs. chosen pressure) | Page 2 | X-axis selector, fleet toggle |
| F5 | Predictive risk matrix (probability × estimated loss, size = anomalies, colour = tier) + top feature importances | Page 3 | Tier pills, hover |
| F6 | Prescriptive maintenance queue with **Schedule inspection** write-back to `fact_maintenance_actions` + editable work-order status log | Page 4 | Simulation clock, look-back slider, row selection, status editor |
| F7 | What-if ROI simulator (reactive vs. predictive annual cost, savings vs. recall sensitivity, break-even recall) | Page 4 | 8 sliders, defaults derived from Gold data + M3 metrics |
| F8 | Admin Panel: user/role management, persisted thresholds (`app_settings`), live row counts, model versions, CSV-vs-Parquet benchmark | Admin | Editable tables, forms |
| + | Fleet downtime heatmap, daily availability trend, sensor correlation matrix, early-warning timeline with lead-time table, model comparison, CSV export on every page | Pages 1–3 | — |

**Signature demo:** log in as `engineer` → *Action & ROI Planner*. The simulation clock defaults to
**5 Jun 2020 00:00**, 10 h before the documented APU-01 air leak: APU-01 is already *Critical*.
Tick it and press **Schedule inspection** → a row lands in `fact_maintenance_actions`. Then open
*ML Risk Monitor* to show the alert crossing the threshold 12 h before onset (lead-time table).

## Code layout

```text
app.py                     # entry point: DB check, bootstrap, auth gate, sidebar filters, role navigation
.streamlit/config.toml     # dark industrial theme
bi_app/
  config.py                # env/DB settings, roles, demo users, sensors, signature event
  db.py                    # psycopg2 helpers (NUMERIC -> float), idempotent app-schema creation
  auth.py                  # bcrypt hashing, seed, login, sign-up UI
  data.py                  # cached Gold queries + failure episodes / lead-time analytics
  theme.py                 # colour palette, Plotly template, KPI tiles and other HTML widgets
  style.css                # page styling (loaded by theme.inject_css)
  context.py               # ViewContext (user + global filter slice)
  views/executive.py | telemetry.py | risk.py | planner.py | admin.py
sql_warehouse/03_init_app_settings.sql   # app_settings table for the Admin threshold panel
```

## Notes for integration (M5)

* The app reads whatever is in `fact_operations` / `fact_predictions`: dummy data (`Dummy_Contract_v0`)
  or the real Spark outputs (02 and 03 replace the APU-01 rows). No code change needed.
* The ML alert threshold defaults to `alert_threshold` in `benchmarks/ml_evaluation_metrics.json`
  (0.675 for `SparkML_LogReg_EN_v4`) and can be overridden in Admin → Thresholds.
* Charts never use dual y-axes (Pareto and the benchmark use stacked or side-by-side panels instead).
  The palette passes colour-blind separation checks on the dark surface; risk tiers always show an icon and a label next to the colour.
* Browser refresh ends the Streamlit session, so you have to log in again (expected Streamlit behaviour).
