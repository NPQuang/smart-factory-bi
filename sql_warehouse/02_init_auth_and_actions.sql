-- ==========================================================
-- APP AUTHENTICATION & PRESCRIPTIVE ACTION TABLES (MODULE M4)
-- ==========================================================

CREATE TABLE IF NOT EXISTS dim_users (
    user_id SERIAL PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL,
    full_name VARCHAR(100) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(30) NOT NULL CHECK (role IN ('Admin', 'Plant Executive', 'Maintenance Engineer')),
    assigned_plant VARCHAR(50) NOT NULL DEFAULT 'All',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fact_maintenance_actions (
    action_id SERIAL PRIMARY KEY,
    machine_id VARCHAR(20) NOT NULL,
    scheduled_by VARCHAR(50) NOT NULL,
    recommended_action TEXT NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'Scheduled'
        CHECK (status IN ('Scheduled', 'In Progress', 'Completed')),
    estimated_cost_usd NUMERIC(10, 2) DEFAULT 400.00,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- NOTE FOR M4 (Streamlit App):
-- On first app launch, if dim_users is empty, seed 3 default demo accounts
-- using bcrypt.hashpw() so graders/presenters can log in immediately:
--   1. admin / admin123       -> role: 'Admin', assigned_plant: 'All'
--   2. exec / exec123         -> role: 'Plant Executive', assigned_plant: 'All'
--   3. engineer / eng123      -> role: 'Maintenance Engineer', assigned_plant: 'Plant North'