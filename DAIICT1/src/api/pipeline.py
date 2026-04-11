"""
Core orchestration pipeline — ties together ingestion, preprocessing,
feature engineering, training, and forecasting.
Used by the API routes.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings
from src.ingestion.m5_loader import M5Loader
from src.ingestion.external_loaders import WeatherLoader, TrendsLoader, EconomicLoader
from src.preprocessing.preprocessor import DataPreprocessor
from src.feature_engineering.feature_builder import FeatureEngineer
from src.models.base import BaseForecaster
from src.models.statistical import ProphetForecaster, ARIMAForecaster
from src.models.ml_models import XGBoostForecaster, LightGBMForecaster
from src.models.deep_learning import LSTMForecaster, NBEATSForecaster
from src.ensemble.ensemble import EnsembleForecaster
from src.scenario_engine.simulator import ScenarioEngine, ScenarioDefinition
from src.utils.insights_engine import InsightsEngine
from src.utils.metrics import MODEL_TRAINING_DURATION, FORECAST_COUNT


# ═══════════════════════════════════════════════
# Global state (in production, use Redis/DB)
# ═══════════════════════════════════════════════
_trained_models: Dict[str, BaseForecaster] = {}
_ensemble: Optional[EnsembleForecaster] = None
_feature_df: Optional[pd.DataFrame] = None
_weather_df: Optional[pd.DataFrame] = None
_trends_df: Optional[pd.DataFrame] = None
_econ_df: Optional[pd.DataFrame] = None
_insights_engine = InsightsEngine()
_scenario_engine = ScenarioEngine()


MODEL_REGISTRY = {
    "prophet": ProphetForecaster,
    "arima": ARIMAForecaster,
    "xgboost": XGBoostForecaster,
    "lightgbm": LightGBMForecaster,
    "lstm": LSTMForecaster,
    "nbeats": NBEATSForecaster,
}


# ═══════════════════════════════════════════════
# Data Pipeline
# ═══════════════════════════════════════════════
def run_data_pipeline(
    max_items: int = 5,
    sample_stores: Optional[List[str]] = None,
    use_synthetic: bool = True,
) -> pd.DataFrame:
    """
    End-to-end data pipeline:
    1. Ingest M5 data
    2. Fetch / generate external data
    3. Preprocess
    4. Engineer features
    """
    global _feature_df, _weather_df, _trends_df, _econ_df

    logger.info("=" * 60)
    logger.info("STARTING DATA PIPELINE")
    logger.info("=" * 60)

    # ── 1. Load sales data ────────────────
    m5 = M5Loader()
    try:
        sales_df = m5.load_as_dataframe(
            max_items=max_items,
            sample_stores=sample_stores or ["CA_1"],
        )
        logger.info("Loaded {} sales rows", len(sales_df))
    except FileNotFoundError:
        logger.warning("M5 dataset not found — generating synthetic sales data")
        sales_df = _generate_synthetic_sales(max_items)

    # ── 2. External data ──────────────────
    weather_loader = WeatherLoader()
    _weather_df = weather_loader.fetch_historical(
        locations=["CA", "TX", "WI"],
        start_date="2023-01-01",
        end_date="2024-12-31",
    )

    trends_loader = TrendsLoader()
    _trends_df = trends_loader.fetch(keywords=["grocery", "snacks", "household"])

    econ_loader = EconomicLoader()
    _econ_df = econ_loader.fetch()

    # ── 3. Preprocess ─────────────────────
    preprocessor = DataPreprocessor()
    sales_clean = preprocessor.run(sales_df)

    # ── 4. Feature engineering ────────────
    fe = FeatureEngineer()
    _feature_df = fe.build_features(
        sales_df=sales_clean,
        weather_df=_weather_df,
        trends_df=_trends_df,
        econ_df=_econ_df,
    )

    # Fill remaining NaNs from lag/rolling
    _feature_df = _feature_df.fillna(0)

    logger.info("DATA PIPELINE COMPLETE — {} rows, {} features",
                len(_feature_df), len(_feature_df.columns))
    return _feature_df


def _generate_synthetic_sales(max_items: int = 5) -> pd.DataFrame:
    """Generate synthetic sales when M5 data is not available."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    items = [f"ITEM_{i:03d}" for i in range(max_items)]
    stores = ["CA_1"]
    rows = []
    for item in items:
        for store in stores:
            base_demand = rng.uniform(5, 50)
            for d in dates:
                seasonal = 5 * np.sin(2 * np.pi * d.dayofyear / 365)
                noise = rng.normal(0, 3)
                sales = max(0, base_demand + seasonal + noise)
                rows.append({
                    "item_id": item,
                    "store_id": store,
                    "dept_id": "DEPT_1",
                    "cat_id": "CAT_1",
                    "state_id": "CA",
                    "date": d,
                    "sales": round(sales, 1),
                    "sell_price": round(rng.uniform(1, 20), 2),
                })
    df = pd.DataFrame(rows)
    df["revenue"] = df["sales"] * df["sell_price"]
    return df


# ═══════════════════════════════════════════════
# Training Pipeline
# ═══════════════════════════════════════════════
def train_models(
    model_names: List[str],
    max_items: int = 5,
    sample_stores: Optional[List[str]] = None,
    use_synthetic: bool = True,
) -> Dict[str, Any]:
    """
    Full training pipeline:
    1. Run data pipeline
    2. Train specified models
    3. Evaluate on validation set
    4. Optimize ensemble weights
    """
    global _trained_models, _ensemble, _feature_df

    run_id = str(uuid.uuid4())[:12]
    start_time = time.time()

    # ── Data pipeline (if not already run) ──
    if _feature_df is None or _feature_df.empty:
        run_data_pipeline(
            max_items=max_items,
            sample_stores=sample_stores,
            use_synthetic=use_synthetic,
        )

    if _feature_df is None or _feature_df.empty:
        return {
            "run_id": run_id,
            "status": "error",
            "message": "Data pipeline produced no data",
        }

    # ── Train/val split ───────────────────
    df = _feature_df.sort_values("date")
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    logger.info("Training set: {} rows | Validation: {} rows", len(train_df), len(val_df))

    # ── Train models ──────────────────────
    all_metrics = {}
    val_forecasts = {}

    for name in model_names:
        if name not in MODEL_REGISTRY:
            logger.warning("Unknown model: {} — skipping", name)
            continue

        try:
            model_class = MODEL_REGISTRY[name]
            model: BaseForecaster = model_class()

            with MODEL_TRAINING_DURATION.labels(model_name=name).time():
                model.fit(train_df, target_col="sales")

            _trained_models[name] = model

            # Evaluate on val set
            horizon = min(len(val_df), settings.forecasting.horizon)
            if horizon > 0:
                fc = model.predict(val_df, horizon=horizon)
                actuals = val_df["sales"].tail(horizon).values
                preds = fc["point_forecast"].values[:len(actuals)]
                metrics = model.evaluate(actuals, preds)
                all_metrics[name] = metrics
                val_forecasts[name] = fc
                logger.info("  {} metrics: {}", name, metrics)

        except Exception as e:
            logger.error("Failed to train {}: {}", name, e)
            all_metrics[name] = {"error": str(e)}

    # ── Ensemble ──────────────────────────
    _ensemble = EnsembleForecaster(models=_trained_models)
    if val_forecasts and len(val_forecasts) > 1:
        val_actuals = val_df["sales"].tail(settings.forecasting.horizon)
        try:
            _ensemble.optimize_weights(val_forecasts, val_actuals)
        except Exception as e:
            logger.warning("Weight optimization failed: {} — using equal weights", e)
            _ensemble.set_equal_weights()
    else:
        _ensemble.set_equal_weights()

    elapsed = time.time() - start_time
    return {
        "run_id": run_id,
        "status": "success",
        "models_trained": list(_trained_models.keys()),
        "metrics": all_metrics,
        "ensemble_weights": _ensemble.weights,
        "training_time_seconds": round(elapsed, 2),
        "message": f"Trained {len(_trained_models)} models in {elapsed:.1f}s",
    }


# ═══════════════════════════════════════════════
# Forecast Generation
# ═══════════════════════════════════════════════
def generate_forecast(
    horizon: int = 12,
    model_names: Optional[List[str]] = None,
    include_ensemble: bool = True,
) -> Dict[str, Any]:
    """Generate forecasts from trained models."""
    global _feature_df, _trained_models, _ensemble

    if not _trained_models:
        return {"error": "No trained models. Call /train first."}

    run_id = str(uuid.uuid4())[:12]
    forecasts = {}

    target_models = model_names or list(_trained_models.keys())

    for name in target_models:
        if name not in _trained_models:
            continue
        try:
            model = _trained_models[name]
            fc = model.predict(_feature_df, horizon=horizon)
            forecasts[name] = fc
            FORECAST_COUNT.labels(model_name=name).inc()
        except Exception as e:
            logger.error("Forecast failed for {}: {}", name, e)

    # Ensemble
    ensemble_fc = None
    if include_ensemble and _ensemble and len(forecasts) > 1:
        try:
            ensemble_fc = _ensemble.combine_forecasts(forecasts)
            forecasts["ensemble"] = ensemble_fc
        except Exception as e:
            logger.error("Ensemble forecast failed: {}", e)

    # Set baseline for scenarios
    baseline = ensemble_fc if ensemble_fc is not None else list(forecasts.values())[0]
    _scenario_engine.set_baseline(baseline)

    return {
        "run_id": run_id,
        "forecasts": forecasts,
        "models_used": list(forecasts.keys()),
    }


# ═══════════════════════════════════════════════
# Scenario Simulation
# ═══════════════════════════════════════════════
def simulate_scenario(
    name: str,
    modifications: Dict[str, Dict],
    horizon: int = 12,
) -> Dict[str, Any]:
    """Run a scenario simulation."""
    if not _trained_models:
        return {"error": "No trained models"}

    # Use the best ML model for scenario
    model_name = "xgboost" if "xgboost" in _trained_models else list(_trained_models.keys())[0]
    model = _trained_models[model_name]

    scenario = ScenarioDefinition(
        name=name,
        modifications=modifications,
    )

    result = _scenario_engine.simulate(
        model=model,
        feature_df=_feature_df,
        scenario=scenario,
        horizon=horizon,
    )

    # Generate AI analysis
    try:
        result["analysis"] = _insights_engine.generate_scenario_analysis(result)
    except Exception as e:
        result["analysis"] = f"Analysis unavailable: {e}"

    return result


# ═══════════════════════════════════════════════
# Insights
# ═══════════════════════════════════════════════
def generate_insights(
    include_shap: bool = True,
) -> Dict[str, Any]:
    """Generate AI-powered insights."""
    results = {}

    # Latest forecast
    fc_result = generate_forecast(horizon=settings.forecasting.horizon)
    if "error" in fc_result:
        return fc_result

    forecasts = fc_result["forecasts"]
    primary_fc = forecasts.get("ensemble", list(forecasts.values())[0])

    # SHAP
    feature_importance = None
    if include_shap:
        for name in ["xgboost", "lightgbm"]:
            if name in _trained_models:
                model_obj = _trained_models[name]
                if hasattr(model_obj, "_models") and 0.50 in model_obj._models:
                    try:
                        exclude = {"sales", "date", "item_id", "store_id", "dept_id",
                                   "cat_id", "state_id", "week_id", "weather_event",
                                   "weather_description"}
                        X = _feature_df[[c for c in _feature_df.columns
                                         if c not in exclude
                                         and np.issubdtype(_feature_df[c].dtype, np.number)]]
                        shap_result = _insights_engine.compute_shap_values(
                            model_obj._models[0.50], X,
                        )
                        feature_importance = shap_result.get("top_features")
                        results["shap"] = shap_result
                    except Exception as e:
                        logger.warning("SHAP failed: {}", e)
                break

    # LLM insights
    results["demand_explanation"] = _insights_engine.generate_demand_explanation(
        primary_fc, feature_importance,
    )

    if _trends_df is not None:
        results["trend_insights"] = _insights_engine.generate_trend_insights(
            _trends_df, primary_fc,
        )

    results["feature_importance"] = feature_importance
    return results
