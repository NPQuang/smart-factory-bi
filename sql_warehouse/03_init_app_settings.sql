-- ==========================================================
-- APP SETTINGS (MODULE M4 — Admin "Threshold" panel)
-- Key/value store the Streamlit Admin panel writes to. The app also creates
-- this table on start-up, so existing Postgres volumes keep working.
-- ==========================================================

CREATE TABLE IF NOT EXISTS app_settings (
    setting_key   VARCHAR(50) PRIMARY KEY,
    setting_value VARCHAR(100) NOT NULL,
    updated_by    VARCHAR(50)  NOT NULL DEFAULT 'system',
    updated_at    TIMESTAMP    DEFAULT CURRENT_TIMESTAMP
);
