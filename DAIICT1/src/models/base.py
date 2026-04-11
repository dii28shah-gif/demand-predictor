"""
Base class for all forecasting models.
Defines the interface that statistical, ML, and DL models must implement.
"""
from __future__ import annotations

import abc
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class BaseForecaster(abc.ABC):
    """Abstract base class for all forecasters."""

    def __init__(self, name: str, quantiles: List[float] = None):
        self.name = name
        self.quantiles = quantiles or [0.10, 0.50, 0.90]
        self.is_fitted = False
        self.model_id = str(uuid.uuid4())[:8]
        self._metrics: Dict[str, float] = {}

    @abc.abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> "BaseForecaster":
        """Train the model."""
        ...

    @abc.abstractmethod
    def predict(
        self,
        df: pd.DataFrame,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate point + probabilistic forecasts.
        Must return a DataFrame with columns: date, point_forecast, p10, p50, p90
        """
        ...

    def evaluate(
        self,
        actuals: np.ndarray,
        predictions: np.ndarray,
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        actuals = np.asarray(actuals, dtype=float)
        predictions = np.asarray(predictions, dtype=float)

        # RMSE
        rmse = float(np.sqrt(np.mean((actuals - predictions) ** 2)))

        # WMAPE
        total_actual = np.sum(np.abs(actuals))
        wmape = float(np.sum(np.abs(actuals - predictions)) / max(total_actual, 1e-8))

        # MAE
        mae = float(np.mean(np.abs(actuals - predictions)))

        # MAPE (handle zeros)
        mask = actuals != 0
        if mask.any():
            mape = float(np.mean(np.abs((actuals[mask] - predictions[mask]) / actuals[mask])))
        else:
            mape = 0.0

        self._metrics = {
            "rmse": round(rmse, 4),
            "wmape": round(wmape, 4),
            "mae": round(mae, 4),
            "mape": round(mape, 4),
        }
        return self._metrics

    def evaluate_coverage(
        self,
        actuals: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> float:
        """Compute prediction interval coverage."""
        actuals = np.asarray(actuals)
        covered = np.sum((actuals >= lower) & (actuals <= upper))
        return float(covered / max(len(actuals), 1))

    @property
    def metrics(self) -> Dict[str, float]:
        return self._metrics
