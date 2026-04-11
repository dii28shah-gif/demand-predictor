"""
Centralized configuration loader.
Reads config.yaml and merges with environment variables.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ──────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data"


def _load_yaml(path: Path) -> dict:
    """Load YAML from disk, substituting ${ENV_VAR} placeholders."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    # Replace ${VAR} with env value (or leave placeholder)
    import re
    for match in re.finditer(r"\$\{(\w+)\}", raw):
        env_key = match.group(1)
        env_val = os.getenv(env_key, match.group(0))
        raw = raw.replace(match.group(0), env_val)
    return yaml.safe_load(raw)


# ──────────────────────────────────────────────
# Pydantic sub-models
# ──────────────────────────────────────────────
class DatabaseConfig(BaseModel):
    engine: str = "duckdb"
    duckdb_path: str = "data/forecaster.duckdb"
    postgres_url: Optional[str] = None


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    cors_origins: List[str] = ["http://localhost:3000"]


class M5DatasetConfig(BaseModel):
    sales_path: str = "data/raw/sales_train_evaluation.csv"
    calendar_path: str = "data/raw/calendar.csv"
    prices_path: str = "data/raw/sell_prices.csv"


class OpenWeatherConfig(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.openweathermap.org/data/2.5"


class GoogleTrendsConfig(BaseModel):
    timeframe: str = "today 12-m"
    geo: str = "US"


class WorldBankConfig(BaseModel):
    indicators: Dict[str, str] = {}
    country: str = "USA"


class DataSourcesConfig(BaseModel):
    m5_dataset: M5DatasetConfig = M5DatasetConfig()
    openweather: OpenWeatherConfig = OpenWeatherConfig()
    google_trends: GoogleTrendsConfig = GoogleTrendsConfig()
    world_bank: WorldBankConfig = WorldBankConfig()


class FeatureEngineeringConfig(BaseModel):
    lag_periods: List[int] = [1, 2, 4, 8, 12]
    rolling_windows: List[int] = [4, 8, 12, 26]
    seasonal_periods: List[int] = [52]


class ProphetConfig(BaseModel):
    enabled: bool = True
    changepoint_prior_scale: float = 0.05
    seasonality_mode: str = "multiplicative"


class XGBoostConfig(BaseModel):
    enabled: bool = True
    n_estimators: int = 500
    max_depth: int = 8
    learning_rate: float = 0.05
    early_stopping_rounds: int = 50


class LightGBMConfig(BaseModel):
    enabled: bool = True
    n_estimators: int = 500
    max_depth: int = 8
    learning_rate: float = 0.05
    num_leaves: int = 63


class LSTMConfig(BaseModel):
    enabled: bool = True
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    sequence_length: int = 26
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 0.001


class ModelsConfig(BaseModel):
    prophet: ProphetConfig = ProphetConfig()
    xgboost: XGBoostConfig = XGBoostConfig()
    lightgbm: LightGBMConfig = LightGBMConfig()
    lstm: LSTMConfig = LSTMConfig()


class EnsembleConfig(BaseModel):
    method: str = "weighted_average"
    optimize_weights: bool = True
    validation_window: int = 12


class ForecastingConfig(BaseModel):
    horizon: int = 12
    quantiles: List[float] = [0.10, 0.50, 0.90]
    hierarchy_levels: List[str] = ["national", "region", "store", "sku"]
    reconciliation: str = "mint"


class ScenarioDefault(BaseModel):
    name: str
    feature: str
    modifier: float


class ScenarioEngineConfig(BaseModel):
    max_simulations: int = 100
    default_scenarios: List[ScenarioDefault] = []


class CacheConfig(BaseModel):
    enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    ttl_seconds: int = 3600


class MonitoringConfig(BaseModel):
    prometheus_enabled: bool = True
    metrics_port: int = 9090


class LLMConfig(BaseModel):
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    max_tokens: int = 1024


# ──────────────────────────────────────────────
# Root settings
# ──────────────────────────────────────────────
class AppSettings(BaseModel):
    name: str = "DemandForecaster"
    version: str = "1.0.0"
    debug: bool = True
    log_level: str = "INFO"


class Settings(BaseModel):
    app: AppSettings = AppSettings()
    database: DatabaseConfig = DatabaseConfig()
    api: APIConfig = APIConfig()
    data_sources: DataSourcesConfig = DataSourcesConfig()
    feature_engineering: FeatureEngineeringConfig = FeatureEngineeringConfig()
    models: ModelsConfig = ModelsConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    forecasting: ForecastingConfig = ForecastingConfig()
    scenario_engine: ScenarioEngineConfig = ScenarioEngineConfig()
    cache: CacheConfig = CacheConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    llm: LLMConfig = LLMConfig()


def load_settings() -> Settings:
    """Load settings from config.yaml + env."""
    if CONFIG_PATH.exists():
        data = _load_yaml(CONFIG_PATH)
        return Settings(**data)
    return Settings()


# Singleton
settings = load_settings()
