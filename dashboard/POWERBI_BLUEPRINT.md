# Module M4: Power BI Dashboard Blueprint (7 Interactive Features)

## 1. Connect Power BI Desktop to Gold Data Warehouse
1. Open **Power BI Desktop** -> **Get Data** -> **PostgreSQL database**.
2. Server: `localhost:5432` | Database: `smart_factory_dw` | Mode: **Import** (fast) or DirectQuery.
3. Credentials: `dw_admin` / `dw_password123` (check `.env`).
4. Select all 5 Star Schema tables:
   - `dim_machine`, `dim_time`, `dim_failure_type`, `fact_operations`, `fact_predictions`
   *(Tip: On Day 1 before Postgres is up, you can load the exact same 5 CSVs from `data/dummy_gold/` and switch sources later.)*

## 2. Verify Star Schema Relationships (Model View)
- `dim_machine[machine_id]` (1) -> (*) `fact_operations[machine_id]`
- `dim_machine[machine_id]` (1) -> (*) `fact_predictions[machine_id]`
- `dim_time[time_id]` (1) -> (*) `fact_operations[time_id]`
- `dim_time[time_id]` (1) -> (*) `fact_predictions[time_id]`
- `dim_failure_type[failure_type_id]` (1) -> (*) `fact_operations[failure_type_id]`
- `dim_failure_type[failure_type_id]` (1) -> (*) `fact_predictions[predicted_failure_id]`

## 3. Essential DAX Measures (Create a `_Measures` table)
```dax
Availability % = AVERAGE(fact_operations[availability_pct])

Total Failure Hours = CALCULATE(COUNTROWS(fact_operations), fact_operations[is_failed] = 1)

Total Downtime Cost = SUM(fact_operations[estimated_cost_usd])

MTBF (Hours) = DIVIDE(COUNTROWS(fact_operations), [Total Failure Hours], 0)

High Risk Alerts = CALCULATE(COUNTROWS(fact_predictions), fact_predictions[risk_tier] IN {"High", "Critical"})

Cumulative Failure Cost % =
VAR CurrentCost = [Total Downtime Cost]
VAR TotalAll = CALCULATE([Total Downtime Cost], ALL(dim_failure_type))
VAR RunningSum =
    CALCULATE(
        [Total Downtime Cost],
        FILTER(ALL(dim_failure_type), [Total Downtime Cost] >= CurrentCost)
    )
RETURN DIVIDE(RunningSum, TotalAll, 0)
```

## 4. The 4 Dashboard Pages (7 Features -> Level 5 Rubric)

| Page | Analytics Stage | Features to Build |
| :--- | :--- | :--- |
| **Page 1: Executive Overview** | Descriptive (*What happened?*) | **F1:** Top KPI Cards (Availability %, Total Failures, MTBF, Downtime Cost $) + Plant/Shift Slicers.<br>**F2:** **Failure Pareto Chart** (Line & Clustered Column: Cost by `failure_name` + `Cumulative Failure Cost %`). |
| **Page 2: Root-Cause Telemetry** | Diagnostic (*Why did it happen?*) | **F3:** **Sensor Time-Series** (`avg_oil_temp_c`, `avg_dv_pressure_bar`, `avg_tp3_bar` over `full_ts`) with failure event markers.<br>**F4:** **Healthy vs. Failed Scatter Plot** (`avg_oil_temp_c` vs `avg_dv_pressure_bar`, Legend = `is_failed`). |
| **Page 3: ML Risk Monitor** | Predictive (*What will happen?*) | **F5:** **Predictive Risk Matrix** (Bubble Chart: X = `estimated_loss_usd`, Y = `failure_probability`, Legend = `risk_tier`, Size = `anomaly_count`). |
| **Page 4: Action & ROI Planner** | Prescriptive (*What should we do?*) | **F6:** **Prescriptive Maintenance Queue** (Conditional-formatted Table sorted by `failure_probability` DESC showing `machine_id`, `risk_tier`, `recommended_action`).<br>**F7:** **What-If ROI Simulator** (Modeling -> New Parameter sliders for `Preventive Cost ($)` and `Unplanned Downtime ($/hr)` computing `Projected Monthly Savings`). |
