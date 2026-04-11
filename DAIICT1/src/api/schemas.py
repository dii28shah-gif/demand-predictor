"""
Pydantic schemas for API request / response models.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════
class TrainRequest(BaseModel):
    models: List[str] = Field(
        default=["xgboost", "lightgbm", "prophet"],
        description="List of model names to train",
    )
    item_ids: Optional[List[str]] = Field(
        default=None, description="Specific item IDs to train on",
    )
    store_ids: Optional[List[str]] = Field(
        default=None, description="Specific store IDs to train on",
    )
    max_items: int = Field(default=5, description="Max items for training (dev)")
    sample_stores: Optional[List[str]] = Field(default=None)
    use_synthetic: bool = Field(
        default=True, description="Use synthetic external data if APIs unavailable",
    )


class TrainResponse(BaseModel):
    run_id: str
    status: str
    models_trained: List[str]
    metrics: Dict[str, Dict[str, float]]
    ensemble_weights: Dict[str, float]
    training_time_seconds: float
    message: str


# ═══════════════════════════════════════════════
# Forecasting
# ═══════════════════════════════════════════════
class ForecastRequest(BaseModel):
    item_id: Optional[str] = None
    store_id: Optional[str] = None
    horizon: int = Field(default=12, ge=1, le=52)
    models: Optional[List[str]] = None
    include_ensemble: bool = True
    hierarchy_level: str = Field(default="sku", description="national|region|store|sku")


class ForecastPoint(BaseModel):
    date: str
    point_forecast: float
    p10: float
    p50: float
    p90: float
    model: str


class ForecastResponse(BaseModel):
    run_id: str
    item_id: Optional[str]
    store_id: Optional[str]
    horizon: int
    forecasts: List[ForecastPoint]
    metadata: Dict[str, Any] = {}


# ═══════════════════════════════════════════════
# Scenarios
# ═══════════════════════════════════════════════
class ScenarioModification(BaseModel):
    feature: str
    type: str = Field(
        default="multiply",
        description="multiply|add|set|pct_change",
    )
    value: float


class ScenarioRequest(BaseModel):
    name: str
    description: str = ""
    modifications: List[ScenarioModification]
    horizon: int = Field(default=12, ge=1, le=52)
    item_id: Optional[str] = None
    store_id: Optional[str] = None


class ScenarioImpact(BaseModel):
    total_baseline_demand: float
    total_scenario_demand: float
    absolute_change: float
    percentage_change: float
    peak_demand_shift: float
    avg_weekly_impact: float


class ScenarioResponse(BaseModel):
    scenario_id: str
    scenario_name: str
    impact: ScenarioImpact
    forecasts: List[ForecastPoint]
    analysis: str = ""


# ═══════════════════════════════════════════════
# Insights
# ═══════════════════════════════════════════════
class InsightsRequest(BaseModel):
    item_id: Optional[str] = None
    store_id: Optional[str] = None
    include_shap: bool = True
    include_trends: bool = True


class InsightsResponse(BaseModel):
    demand_explanation: str
    trend_insights: Optional[str] = None
    feature_importance: Optional[List[Dict[str, Any]]] = None
    recommendations: Optional[str] = None


# ═══════════════════════════════════════════════
# Pipeline status
# ═══════════════════════════════════════════════
class PipelineStatusResponse(BaseModel):
    status: str
    tables: Dict[str, int]  # table_name: row_count
    last_updated: Optional[str] = None


# ═══════════════════════════════════════════════
# Health
# ═══════════════════════════════════════════════
class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    database: str
    models_loaded: int = 0
