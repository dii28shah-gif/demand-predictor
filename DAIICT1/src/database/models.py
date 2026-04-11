"""
SQLAlchemy ORM models — database schema for the forecasting system.
Tables: sales_data, weather_data, trends_data, economic_data,
        features, forecasts, scenarios, model_registry
"""
from __future__ import annotations

import datetime as dt
from sqlalchemy import (
    Column, Integer, BigInteger, Float, String, Text, DateTime,
    Date, Boolean, JSON, ForeignKey, Index, UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""
    pass


# ──────────────────────────────────────────────
# 1. Sales Data
# ──────────────────────────────────────────────
class SalesData(Base):
    __tablename__ = "sales_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    item_id = Column(String(64), nullable=False, index=True)
    store_id = Column(String(32), nullable=False, index=True)
    dept_id = Column(String(32), nullable=True)
    cat_id = Column(String(32), nullable=True)
    state_id = Column(String(8), nullable=True)
    date = Column(Date, nullable=False, index=True)
    sales = Column(Float, nullable=False, default=0.0)
    sell_price = Column(Float, nullable=True)
    revenue = Column(Float, nullable=True)
    week_id = Column(String(16), nullable=True)

    __table_args__ = (
        Index("ix_sales_item_store_date", "item_id", "store_id", "date"),
        UniqueConstraint("item_id", "store_id", "date", name="uq_sales_row"),
    )


# ──────────────────────────────────────────────
# 2. Weather Data
# ──────────────────────────────────────────────
class WeatherData(Base):
    __tablename__ = "weather_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    location = Column(String(64), nullable=False, index=True)
    state_id = Column(String(8), nullable=True)
    date = Column(Date, nullable=False, index=True)
    temperature_avg = Column(Float, nullable=True)
    temperature_min = Column(Float, nullable=True)
    temperature_max = Column(Float, nullable=True)
    rainfall_mm = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    weather_event = Column(String(64), nullable=True)
    weather_description = Column(String(256), nullable=True)

    __table_args__ = (
        Index("ix_weather_loc_date", "location", "date"),
    )


# ──────────────────────────────────────────────
# 3. Trends Data (Google Trends)
# ──────────────────────────────────────────────
class TrendsData(Base):
    __tablename__ = "trends_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    keyword = Column(String(128), nullable=False, index=True)
    date = Column(Date, nullable=False, index=True)
    interest = Column(Float, nullable=True)
    geo = Column(String(8), nullable=True)

    __table_args__ = (
        Index("ix_trends_keyword_date", "keyword", "date"),
    )


# ──────────────────────────────────────────────
# 4. Economic Indicators
# ──────────────────────────────────────────────
class EconomicData(Base):
    __tablename__ = "economic_data"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    indicator = Column(String(64), nullable=False, index=True)
    country = Column(String(8), nullable=True)
    date = Column(Date, nullable=False, index=True)
    value = Column(Float, nullable=True)

    __table_args__ = (
        Index("ix_econ_indicator_date", "indicator", "date"),
    )


# ──────────────────────────────────────────────
# 5. Engineered Features
# ──────────────────────────────────────────────
class FeatureStore(Base):
    __tablename__ = "features"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    item_id = Column(String(64), nullable=False, index=True)
    store_id = Column(String(32), nullable=False, index=True)
    date = Column(Date, nullable=False, index=True)
    feature_vector = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    __table_args__ = (
        Index("ix_features_item_store_date", "item_id", "store_id", "date"),
    )


# ──────────────────────────────────────────────
# 6. Forecasts
# ──────────────────────────────────────────────
class Forecast(Base):
    __tablename__ = "forecasts"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    run_id = Column(String(64), nullable=False, index=True)
    model_name = Column(String(64), nullable=False)
    item_id = Column(String(64), nullable=False, index=True)
    store_id = Column(String(32), nullable=False, index=True)
    hierarchy_level = Column(String(32), nullable=True)
    date = Column(Date, nullable=False)
    forecast_date = Column(Date, nullable=False)
    p10 = Column(Float, nullable=True)
    p50 = Column(Float, nullable=True)
    p90 = Column(Float, nullable=True)
    point_forecast = Column(Float, nullable=True)
    actual = Column(Float, nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)

    __table_args__ = (
        Index("ix_forecast_run_item", "run_id", "item_id", "store_id"),
    )


# ──────────────────────────────────────────────
# 7. Scenarios
# ──────────────────────────────────────────────
class Scenario(Base):
    __tablename__ = "scenarios"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    scenario_name = Column(String(128), nullable=False)
    description = Column(Text, nullable=True)
    parameters = Column(JSON, nullable=False)
    base_forecast_run_id = Column(String(64), nullable=True)
    result_forecast_run_id = Column(String(64), nullable=True)
    impact_summary = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=dt.datetime.utcnow)


# ──────────────────────────────────────────────
# 8. Model Registry
# ──────────────────────────────────────────────
class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    model_name = Column(String(64), nullable=False)
    version = Column(String(32), nullable=False)
    artifact_path = Column(String(512), nullable=True)
    metrics = Column(JSON, nullable=True)
    hyperparameters = Column(JSON, nullable=True)
    is_active = Column(Boolean, default=True)
    trained_at = Column(DateTime, default=dt.datetime.utcnow)

    __table_args__ = (
        UniqueConstraint("model_name", "version", name="uq_model_version"),
    )
