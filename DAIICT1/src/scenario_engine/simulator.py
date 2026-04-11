"""
Scenario Simulation Engine:
  - Modify feature values (prices, weather, supply, etc.)
  - Re-run forecasts with modified inputs
  - Compute impact metrics (delta vs baseline)
"""
from __future__ import annotations

import copy
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster


class ScenarioDefinition:
    """Defines a what-if scenario."""

    def __init__(
        self,
        name: str,
        description: str = "",
        modifications: Optional[Dict[str, Any]] = None,
    ):
        self.id = str(uuid.uuid4())[:8]
        self.name = name
        self.description = description
        self.modifications = modifications or {}
        # modifications format:
        # {
        #   "feature_name": {"type": "multiply", "value": 1.10},
        #   "feature_name2": {"type": "add", "value": 5.0},
        #   "feature_name3": {"type": "set", "value": 0},
        # }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "modifications": self.modifications,
        }


class ScenarioEngine:
    """
    Simulate what-if scenarios by modifying feature values
    and re-forecasting with existing trained models.
    """

    def __init__(self):
        self._baseline_forecast: Optional[pd.DataFrame] = None
        self._results: List[Dict] = []

    def set_baseline(self, forecast_df: pd.DataFrame) -> None:
        """Set the baseline (no-change) forecast."""
        self._baseline_forecast = forecast_df.copy()

    def apply_scenario(
        self,
        feature_df: pd.DataFrame,
        scenario: ScenarioDefinition,
    ) -> pd.DataFrame:
        """
        Apply scenario modifications to the feature DataFrame.
        Returns a modified copy.
        """
        df = feature_df.copy()

        for feature, mod in scenario.modifications.items():
            if feature not in df.columns:
                logger.warning("Feature '{}' not found in DataFrame, skipping", feature)
                continue

            mod_type = mod.get("type", "multiply")
            mod_value = mod.get("value", 1.0)

            if mod_type == "multiply":
                df[feature] = df[feature] * mod_value
            elif mod_type == "add":
                df[feature] = df[feature] + mod_value
            elif mod_type == "set":
                df[feature] = mod_value
            elif mod_type == "pct_change":
                df[feature] = df[feature] * (1.0 + mod_value / 100.0)
            else:
                logger.warning("Unknown modification type '{}' for '{}'", mod_type, feature)

            logger.info(
                "Scenario '{}': {} {} by {} ({})",
                scenario.name, feature, mod_type, mod_value,
                "applied" if feature in df.columns else "skipped",
            )

        return df

    def simulate(
        self,
        model: BaseForecaster,
        feature_df: pd.DataFrame,
        scenario: ScenarioDefinition,
        horizon: int = 12,
    ) -> Dict[str, Any]:
        """
        Run a full scenario simulation:
        1. Modify features
        2. Re-forecast
        3. Compare with baseline
        4. Return impact summary
        """
        # 1. Apply modifications
        modified_df = self.apply_scenario(feature_df, scenario)

        # 2. Re-forecast
        scenario_forecast = model.predict(modified_df, horizon=horizon)

        # 3. Compute impact
        impact = self._compute_impact(scenario_forecast, scenario)

        result = {
            "scenario_id": scenario.id,
            "scenario_name": scenario.name,
            "scenario_params": scenario.to_dict(),
            "forecast": scenario_forecast,
            "impact": impact,
        }

        self._results.append(result)
        logger.info("Scenario '{}' simulated — impact: {}", scenario.name, impact)
        return result

    def _compute_impact(
        self,
        scenario_forecast: pd.DataFrame,
        scenario: ScenarioDefinition,
    ) -> Dict[str, Any]:
        """Compute the delta between scenario and baseline forecasts."""
        if self._baseline_forecast is None:
            return {"warning": "No baseline set — cannot compute impact"}

        baseline = self._baseline_forecast
        scenario_vals = scenario_forecast["point_forecast"].values
        baseline_vals = baseline["point_forecast"].values

        # Align lengths
        min_len = min(len(scenario_vals), len(baseline_vals))
        s = scenario_vals[:min_len]
        b = baseline_vals[:min_len]

        total_baseline = float(b.sum())
        total_scenario = float(s.sum())
        abs_change = total_scenario - total_baseline
        pct_change = (abs_change / max(abs(total_baseline), 1e-8)) * 100

        return {
            "total_baseline_demand": round(total_baseline, 2),
            "total_scenario_demand": round(total_scenario, 2),
            "absolute_change": round(abs_change, 2),
            "percentage_change": round(pct_change, 2),
            "peak_demand_shift": round(float(s.max() - b.max()), 2),
            "avg_weekly_impact": round(abs_change / max(min_len, 1), 2),
        }

    def get_results_summary(self) -> pd.DataFrame:
        """Summarise all simulated scenarios."""
        rows = []
        for r in self._results:
            impact = r["impact"]
            rows.append({
                "scenario_id": r["scenario_id"],
                "scenario_name": r["scenario_name"],
                **{k: v for k, v in impact.items() if k != "warning"},
            })
        return pd.DataFrame(rows)

    # ──────────────────────────────────────
    # Predefined scenarios
    # ──────────────────────────────────────
    @staticmethod
    def price_increase(pct: float = 10.0) -> ScenarioDefinition:
        return ScenarioDefinition(
            name=f"price_increase_{pct}pct",
            description=f"Simulate {pct}% price increase",
            modifications={
                "sell_price": {"type": "pct_change", "value": pct},
                "price_relative": {"type": "multiply", "value": 1 + pct / 100},
            },
        )

    @staticmethod
    def supply_disruption(reduction_pct: float = 50.0) -> ScenarioDefinition:
        return ScenarioDefinition(
            name=f"supply_disruption_{reduction_pct}pct",
            description=f"Simulate {reduction_pct}% supply reduction",
            modifications={
                "rolling_mean_4": {"type": "multiply", "value": 1 - reduction_pct / 100},
            },
        )

    @staticmethod
    def weather_extreme(temp_increase: float = 10.0) -> ScenarioDefinition:
        return ScenarioDefinition(
            name=f"weather_extreme_+{temp_increase}C",
            description=f"Simulate {temp_increase}°C temperature increase",
            modifications={
                "temperature_avg": {"type": "add", "value": temp_increase},
                "temperature_max": {"type": "add", "value": temp_increase},
            },
        )

    @staticmethod
    def demand_spike(multiplier: float = 2.0) -> ScenarioDefinition:
        return ScenarioDefinition(
            name=f"demand_spike_{multiplier}x",
            description=f"Simulate {multiplier}x demand spike",
            modifications={
                "lag_1": {"type": "multiply", "value": multiplier},
                "rolling_mean_4": {"type": "multiply", "value": multiplier},
            },
        )
