"""
Raw SQL schema for reference / PostgreSQL deployment.
Run this against a PostgreSQL instance to create the schema.
"""

SCHEMA_SQL = """
-- ============================================================
-- Multi-Source Demand Forecasting — Database Schema
-- ============================================================

-- 1. SALES DATA
CREATE TABLE IF NOT EXISTS sales_data (
    id              BIGSERIAL PRIMARY KEY,
    item_id         VARCHAR(64)   NOT NULL,
    store_id        VARCHAR(32)   NOT NULL,
    dept_id         VARCHAR(32),
    cat_id          VARCHAR(32),
    state_id        VARCHAR(8),
    date            DATE          NOT NULL,
    sales           DOUBLE PRECISION NOT NULL DEFAULT 0,
    sell_price      DOUBLE PRECISION,
    revenue         DOUBLE PRECISION,
    week_id         VARCHAR(16),
    UNIQUE (item_id, store_id, date)
);
CREATE INDEX IF NOT EXISTS ix_sales_item_store_date
    ON sales_data (item_id, store_id, date);

-- 2. WEATHER DATA
CREATE TABLE IF NOT EXISTS weather_data (
    id                  BIGSERIAL PRIMARY KEY,
    location            VARCHAR(64)   NOT NULL,
    state_id            VARCHAR(8),
    date                DATE          NOT NULL,
    temperature_avg     DOUBLE PRECISION,
    temperature_min     DOUBLE PRECISION,
    temperature_max     DOUBLE PRECISION,
    rainfall_mm         DOUBLE PRECISION,
    humidity            DOUBLE PRECISION,
    weather_event       VARCHAR(64),
    weather_description VARCHAR(256)
);
CREATE INDEX IF NOT EXISTS ix_weather_loc_date
    ON weather_data (location, date);

-- 3. TRENDS DATA
CREATE TABLE IF NOT EXISTS trends_data (
    id          BIGSERIAL PRIMARY KEY,
    keyword     VARCHAR(128)  NOT NULL,
    date        DATE          NOT NULL,
    interest    DOUBLE PRECISION,
    geo         VARCHAR(8)
);
CREATE INDEX IF NOT EXISTS ix_trends_keyword_date
    ON trends_data (keyword, date);

-- 4. ECONOMIC INDICATORS
CREATE TABLE IF NOT EXISTS economic_data (
    id          BIGSERIAL PRIMARY KEY,
    indicator   VARCHAR(64)   NOT NULL,
    country     VARCHAR(8),
    date        DATE          NOT NULL,
    value       DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS ix_econ_indicator_date
    ON economic_data (indicator, date);

-- 5. ENGINEERED FEATURES
CREATE TABLE IF NOT EXISTS features (
    id              BIGSERIAL PRIMARY KEY,
    item_id         VARCHAR(64)   NOT NULL,
    store_id        VARCHAR(32)   NOT NULL,
    date            DATE          NOT NULL,
    feature_vector  JSONB         NOT NULL,
    created_at      TIMESTAMP     DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_features_item_store_date
    ON features (item_id, store_id, date);

-- 6. FORECASTS
CREATE TABLE IF NOT EXISTS forecasts (
    id              BIGSERIAL PRIMARY KEY,
    run_id          VARCHAR(64)   NOT NULL,
    model_name      VARCHAR(64)   NOT NULL,
    item_id         VARCHAR(64)   NOT NULL,
    store_id        VARCHAR(32)   NOT NULL,
    hierarchy_level VARCHAR(32),
    date            DATE          NOT NULL,
    forecast_date   DATE          NOT NULL,
    p10             DOUBLE PRECISION,
    p50             DOUBLE PRECISION,
    p90             DOUBLE PRECISION,
    point_forecast  DOUBLE PRECISION,
    actual          DOUBLE PRECISION,
    created_at      TIMESTAMP     DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_forecast_run_item
    ON forecasts (run_id, item_id, store_id);

-- 7. SCENARIOS
CREATE TABLE IF NOT EXISTS scenarios (
    id                      BIGSERIAL PRIMARY KEY,
    scenario_name           VARCHAR(128)  NOT NULL,
    description             TEXT,
    parameters              JSONB         NOT NULL,
    base_forecast_run_id    VARCHAR(64),
    result_forecast_run_id  VARCHAR(64),
    impact_summary          JSONB,
    created_at              TIMESTAMP     DEFAULT NOW()
);

-- 8. MODEL REGISTRY
CREATE TABLE IF NOT EXISTS model_registry (
    id              BIGSERIAL PRIMARY KEY,
    model_name      VARCHAR(64)   NOT NULL,
    version         VARCHAR(32)   NOT NULL,
    artifact_path   VARCHAR(512),
    metrics         JSONB,
    hyperparameters JSONB,
    is_active       BOOLEAN       DEFAULT TRUE,
    trained_at      TIMESTAMP     DEFAULT NOW(),
    UNIQUE (model_name, version)
);
"""
