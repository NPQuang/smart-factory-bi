-- ============================================================================
-- GOLD DATA WAREHOUSE: STAR SCHEMA (Data Contract)
-- Smart Factory Predictive Maintenance & OEE Intelligence Platform
-- ============================================================================

-- 1. DIMENSION: Machines / Industrial Assets
CREATE TABLE IF NOT EXISTS dim_machine (
    machine_id           VARCHAR(20) PRIMARY KEY,
    machine_name         VARCHAR(120) NOT NULL,
    machine_type         VARCHAR(80)  NOT NULL,
    plant_name           VARCHAR(80)  NOT NULL,
    production_line      VARCHAR(40)  NOT NULL,
    install_year         INT          NOT NULL,
    rated_pressure_bar   NUMERIC(5,2) NOT NULL,
    downtime_cost_per_hr NUMERIC(10,2) NOT NULL
);

-- 2. DIMENSION: Time (Hourly Granularity for fast BI slicing)
CREATE TABLE IF NOT EXISTS dim_time (
    time_id      BIGINT PRIMARY KEY,          -- Format: YYYYMMDDHH (e.g., 2020060510)
    full_ts      TIMESTAMP NOT NULL UNIQUE,
    date_val     DATE      NOT NULL,
    year_num     INT       NOT NULL,
    month_num    INT       NOT NULL,
    month_name   VARCHAR(15) NOT NULL,
    week_num     INT       NOT NULL,
    day_of_week  VARCHAR(15) NOT NULL,
    hour_of_day  INT       NOT NULL,
    shift_name   VARCHAR(20) NOT NULL         -- Morning (06-14), Afternoon (14-22), Night (22-06)
);

-- 3. DIMENSION: Failure Types (Powers Pareto & Prescriptive Maintenance)
CREATE TABLE IF NOT EXISTS dim_failure_type (
    failure_type_id     INT PRIMARY KEY,
    failure_code        VARCHAR(30)   NOT NULL UNIQUE,
    failure_name        VARCHAR(100)  NOT NULL,
    severity            VARCHAR(20)   NOT NULL,
    avg_repair_cost     NUMERIC(10,2) NOT NULL,
    avg_preventive_cost NUMERIC(10,2) NOT NULL,
    recommended_action  TEXT          NOT NULL
);

-- 4. FACT TABLE 1: Hourly Operational Telemetry & Actual Failures
CREATE TABLE IF NOT EXISTS fact_operations (
    op_id                BIGSERIAL PRIMARY KEY,
    time_id              BIGINT      NOT NULL REFERENCES dim_time(time_id),
    machine_id           VARCHAR(20) NOT NULL REFERENCES dim_machine(machine_id),
    failure_type_id      INT         NOT NULL REFERENCES dim_failure_type(failure_type_id),
    sample_count         INT         NOT NULL,
    avg_tp2_bar          NUMERIC(8,4),
    avg_tp3_bar          NUMERIC(8,4),
    avg_h1_bar           NUMERIC(8,4),
    avg_dv_pressure_bar  NUMERIC(8,4),
    avg_reservoirs_bar   NUMERIC(8,4),
    avg_oil_temp_c       NUMERIC(8,4),
    max_oil_temp_c       NUMERIC(8,4),
    avg_motor_current_a  NUMERIC(8,4),
    comp_active_ratio    NUMERIC(6,4),        -- % of hour compressor intake active
    lps_alarm_count      INT DEFAULT 0,       -- Low Pressure Switch trigger count
    anomaly_count        INT DEFAULT 0,       -- IQR/rule-based sensor outlier count
    is_failed            SMALLINT NOT NULL DEFAULT 0,  -- 0 = Healthy, 1 = Failure interval
    downtime_mins        NUMERIC(6,2) NOT NULL DEFAULT 0.0,
    availability_pct     NUMERIC(6,4) NOT NULL DEFAULT 1.0,
    estimated_cost_usd   NUMERIC(12,2) NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_fact_ops_time    ON fact_operations(time_id);
CREATE INDEX IF NOT EXISTS idx_fact_ops_machine ON fact_operations(machine_id);
CREATE INDEX IF NOT EXISTS idx_fact_ops_failure ON fact_operations(failure_type_id);

-- 5. FACT TABLE 2: Spark MLlib Predictive Failure Risk Scores
CREATE TABLE IF NOT EXISTS fact_predictions (
    pred_id                BIGSERIAL PRIMARY KEY,
    time_id                BIGINT      NOT NULL REFERENCES dim_time(time_id),
    machine_id             VARCHAR(20) NOT NULL REFERENCES dim_machine(machine_id),
    predicted_failure_id   INT         NOT NULL REFERENCES dim_failure_type(failure_type_id),
    failure_probability    NUMERIC(6,4) NOT NULL,  -- 0.0000 to 1.0000
    risk_tier              VARCHAR(20)  NOT NULL,  -- Low, Medium, High, Critical
    actual_failed_next_12h SMALLINT,               -- Ground truth label for evaluation
    estimated_loss_usd     NUMERIC(12,2) NOT NULL,
    model_version          VARCHAR(40)  NOT NULL DEFAULT 'SparkML_RF_v1'
);

CREATE INDEX IF NOT EXISTS idx_fact_pred_time    ON fact_predictions(time_id);
CREATE INDEX IF NOT EXISTS idx_fact_pred_machine ON fact_predictions(machine_id);
CREATE INDEX IF NOT EXISTS idx_fact_pred_risk    ON fact_predictions(risk_tier);

-- ============================================================================
-- READY-TO-USE BI VIEWS (Shortcuts for Power BI)
-- ============================================================================

CREATE OR REPLACE VIEW vw_maintenance_queue AS
SELECT
    p.machine_id,
    m.machine_name,
    m.plant_name,
    m.production_line,
    t.full_ts AS latest_scored_ts,
    p.failure_probability,
    p.risk_tier,
    f.failure_name AS predicted_failure_mode,
    f.severity,
    p.estimated_loss_usd,
    f.avg_preventive_cost,
    (p.estimated_loss_usd - f.avg_preventive_cost) AS net_preventable_savings_usd,
    f.recommended_action
FROM fact_predictions p
JOIN dim_machine m ON p.machine_id = m.machine_id
JOIN dim_time t ON p.time_id = t.time_id
JOIN dim_failure_type f ON p.predicted_failure_id = f.failure_type_id
WHERE p.risk_tier IN ('High', 'Critical')
ORDER BY p.failure_probability DESC, p.estimated_loss_usd DESC;

CREATE OR REPLACE VIEW vw_failure_pareto AS
SELECT
    f.failure_code,
    f.failure_name,
    f.severity,
    COUNT(*) AS failure_hours,
    SUM(o.downtime_mins) AS total_downtime_mins,
    SUM(o.estimated_cost_usd) AS total_cost_usd
FROM fact_operations o
JOIN dim_failure_type f ON o.failure_type_id = f.failure_type_id
WHERE o.is_failed = 1
GROUP BY f.failure_code, f.failure_name, f.severity
ORDER BY total_cost_usd DESC;
