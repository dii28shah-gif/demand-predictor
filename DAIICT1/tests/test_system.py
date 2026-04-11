"""
Test suite for the Demand Forecasting System.
Run: pytest tests/ -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════
# Test Data Generators
# ═══════════════════════════════════════════════
def make_sample_sales(n_items=2, n_weeks=52) -> pd.DataFrame:
    """Generate sample weekly sales data."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    rows = []
    for item_idx in range(n_items):
        for d in dates:
            base = 20 + 10 * item_idx
            seasonal = 5 * np.sin(2 * np.pi * d.dayofyear / 365)
            rows.append({
                "item_id": f"ITEM_{item_idx:03d}",
                "store_id": "CA_1",
                "dept_id": "DEPT_1",
                "cat_id": "CAT_1",
                "state_id": "CA",
                "date": d,
                "sales": round(max(0, base + seasonal + rng.normal(0, 3)), 1),
                "sell_price": round(rng.uniform(2, 15), 2),
            })
    df = pd.DataFrame(rows)
    df["revenue"] = df["sales"] * df["sell_price"]
    return df


def make_sample_weather(n_weeks=52) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    return pd.DataFrame({
        "location": "CA",
        "state_id": "CA",
        "date": dates,
        "temperature_avg": [15 + 10 * np.sin(2 * np.pi * d.dayofyear / 365) + rng.normal(0, 2) for d in dates],
        "temperature_min": [10 + 8 * np.sin(2 * np.pi * d.dayofyear / 365) for d in dates],
        "temperature_max": [20 + 12 * np.sin(2 * np.pi * d.dayofyear / 365) for d in dates],
        "rainfall_mm": [max(0, rng.normal(5, 10)) for _ in dates],
        "humidity": [rng.uniform(30, 80) for _ in dates],
    })


def make_sample_trends(n_weeks=52) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    rows = []
    for kw in ["grocery", "snacks"]:
        for d in dates:
            rows.append({
                "keyword": kw,
                "date": d,
                "interest": round(50 + rng.normal(0, 10), 1),
                "geo": "US",
            })
    return pd.DataFrame(rows)


def make_sample_econ(n_weeks=52) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    rows = []
    for ind in ["inflation", "fuel_price", "unemployment"]:
        for d in dates:
            rows.append({
                "indicator": ind,
                "country": "USA",
                "date": d,
                "value": round(rng.normal(3, 1), 2),
            })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════
# Preprocessing Tests
# ═══════════════════════════════════════════════
class TestPreprocessor:

    def test_fill_missing(self):
        from src.preprocessing.preprocessor import DataPreprocessor
        df = make_sample_sales()
        df.loc[0, "sales"] = np.nan
        proc = DataPreprocessor()
        result = proc.fill_missing(df)
        assert result["sales"].isna().sum() == 0

    def test_clip_outliers(self):
        from src.preprocessing.preprocessor import DataPreprocessor
        df = make_sample_sales()
        df.loc[0, "sales"] = 99999
        proc = DataPreprocessor()
        result = proc.clip_outliers(df)
        assert result["sales"].max() < 99999

    def test_weekly_aggregation(self):
        from src.preprocessing.preprocessor import DataPreprocessor
        # Generate daily data
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=365, freq="D")
        df = pd.DataFrame({
            "item_id": "ITEM_001",
            "store_id": "CA_1",
            "date": dates,
            "sales": [max(0, rng.normal(20, 5)) for _ in dates],
            "sell_price": 5.0,
            "revenue": 100.0,
        })
        proc = DataPreprocessor()
        weekly = proc.aggregate_to_weekly(df, group_cols=["item_id", "store_id"])
        assert len(weekly) < len(df)

    def test_psi_computation(self):
        from src.preprocessing.preprocessor import DataPreprocessor
        rng = np.random.default_rng(42)
        ref = pd.Series(rng.normal(10, 2, 1000))
        cur = pd.Series(rng.normal(10, 2, 1000))
        proc = DataPreprocessor()
        psi = proc.compute_psi(ref, cur)
        assert psi >= 0
        assert psi < 0.1  # similar distributions


# ═══════════════════════════════════════════════
# Feature Engineering Tests
# ═══════════════════════════════════════════════
class TestFeatureEngineering:

    def test_lag_features(self):
        from src.feature_engineering.feature_builder import FeatureEngineer
        df = make_sample_sales()
        fe = FeatureEngineer()
        result = fe.add_lag_features(df, lags=[1, 2])
        assert "lag_1" in result.columns
        assert "lag_2" in result.columns

    def test_rolling_features(self):
        from src.feature_engineering.feature_builder import FeatureEngineer
        df = make_sample_sales()
        fe = FeatureEngineer()
        result = fe.add_rolling_features(df, windows=[4])
        assert "rolling_mean_4" in result.columns
        assert "rolling_std_4" in result.columns

    def test_calendar_features(self):
        from src.feature_engineering.feature_builder import FeatureEngineer
        df = make_sample_sales()
        fe = FeatureEngineer()
        result = fe.add_calendar_features(df)
        assert "month_sin" in result.columns
        assert "week_of_year" in result.columns

    def test_full_pipeline(self):
        from src.feature_engineering.feature_builder import FeatureEngineer
        sales = make_sample_sales()
        weather = make_sample_weather()
        trends = make_sample_trends()
        econ = make_sample_econ()
        fe = FeatureEngineer()
        result = fe.build_features(sales, weather, trends, econ)
        assert len(result) > 0
        assert len(result.columns) > len(sales.columns)


# ═══════════════════════════════════════════════
# Model Tests
# ═══════════════════════════════════════════════
class TestModels:

    def _get_feature_df(self):
        from src.feature_engineering.feature_builder import FeatureEngineer
        sales = make_sample_sales()
        fe = FeatureEngineer()
        df = fe.build_features(sales)
        return df.fillna(0)

    def test_xgboost(self):
        from src.models.ml_models import XGBoostForecaster
        df = self._get_feature_df()
        model = XGBoostForecaster()
        model.fit(df, target_col="sales")
        assert model.is_fitted
        fc = model.predict(df, horizon=4)
        assert len(fc) == 4
        assert "p10" in fc.columns
        assert "p50" in fc.columns
        assert "p90" in fc.columns

    def test_lightgbm(self):
        from src.models.ml_models import LightGBMForecaster
        df = self._get_feature_df()
        model = LightGBMForecaster()
        model.fit(df, target_col="sales")
        assert model.is_fitted
        fc = model.predict(df, horizon=4)
        assert len(fc) == 4

    def test_base_evaluate(self):
        from src.models.ml_models import XGBoostForecaster
        model = XGBoostForecaster()
        actuals = np.array([10, 20, 30, 40])
        preds = np.array([11, 19, 31, 38])
        metrics = model.evaluate(actuals, preds)
        assert "rmse" in metrics
        assert "wmape" in metrics
        assert metrics["rmse"] > 0


# ═══════════════════════════════════════════════
# Ensemble Tests
# ═══════════════════════════════════════════════
class TestEnsemble:

    def test_equal_weights(self):
        from src.ensemble.ensemble import EnsembleForecaster
        from src.models.ml_models import XGBoostForecaster, LightGBMForecaster
        ens = EnsembleForecaster(models={
            "xgboost": XGBoostForecaster(),
            "lightgbm": LightGBMForecaster(),
        })
        weights = ens.set_equal_weights()
        assert len(weights) == 2
        assert abs(sum(weights.values()) - 1.0) < 0.01

    def test_combine_forecasts(self):
        from src.ensemble.ensemble import EnsembleForecaster
        dates = pd.date_range("2024-01-01", periods=4, freq="W-MON")
        fc1 = pd.DataFrame({
            "date": dates, "point_forecast": [10, 20, 30, 40],
            "p10": [8, 16, 24, 32], "p50": [10, 20, 30, 40], "p90": [12, 24, 36, 48],
        })
        fc2 = pd.DataFrame({
            "date": dates, "point_forecast": [12, 22, 28, 42],
            "p10": [9, 17, 22, 34], "p50": [12, 22, 28, 42], "p90": [15, 27, 34, 50],
        })
        ens = EnsembleForecaster()
        ens.weights = {"model_a": 0.6, "model_b": 0.4}
        combined = ens.combine_forecasts({"model_a": fc1, "model_b": fc2})
        assert len(combined) == 4
        assert "point_forecast" in combined.columns


# ═══════════════════════════════════════════════
# Scenario Engine Tests
# ═══════════════════════════════════════════════
class TestScenarioEngine:

    def test_apply_scenario(self):
        from src.scenario_engine.simulator import ScenarioEngine, ScenarioDefinition
        engine = ScenarioEngine()
        df = pd.DataFrame({"sell_price": [10.0, 20.0], "sales": [100, 200]})
        scenario = ScenarioDefinition(
            name="test",
            modifications={"sell_price": {"type": "multiply", "value": 1.1}},
        )
        result = engine.apply_scenario(df, scenario)
        assert result["sell_price"].iloc[0] == pytest.approx(11.0)

    def test_predefined_scenarios(self):
        from src.scenario_engine.simulator import ScenarioEngine
        s1 = ScenarioEngine.price_increase(10)
        assert s1.name == "price_increase_10.0pct"

        s2 = ScenarioEngine.weather_extreme(5)
        assert "temperature_avg" in s2.modifications


# ═══════════════════════════════════════════════
# API Tests (using TestClient)
# ═══════════════════════════════════════════════
class TestAPI:

    def test_health(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"

    def test_root(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        client = TestClient(app)
        response = client.get("/")
        assert response.status_code == 200
