"""
Statistical forecasting models:
  - Prophet (Facebook/Meta)
  - ARIMA / Auto-ARIMA (via statsmodels)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster
from src.utils.config import settings


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet wrapper with quantile outputs."""

    def __init__(self, quantiles: List[float] = None):
        super().__init__(name="prophet", quantiles=quantiles)
        cfg = settings.models.prophet
        self.changepoint_prior_scale = cfg.changepoint_prior_scale
        self.seasonality_mode = cfg.seasonality_mode
        self._model = None

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> "ProphetForecaster":
        from prophet import Prophet

        logger.info("Training Prophet model...")
        df = train_df[[kwargs.get("date_col", "date"), target_col]].copy()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])

        self._model = Prophet(
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_mode=self.seasonality_mode,
            weekly_seasonality=True,
            yearly_seasonality=True,
            interval_width=0.80,
        )
        self._model.fit(df)
        self.is_fitted = True
        logger.info("Prophet training complete")
        return self

    def predict(
        self,
        df: pd.DataFrame = None,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Prophet model not fitted")

        future = self._model.make_future_dataframe(periods=horizon, freq="W")
        forecast = self._model.predict(future)

        # Map Prophet columns to standard output
        result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon).copy()
        result.columns = ["date", "point_forecast", "p10", "p90"]
        result["p50"] = result["point_forecast"]
        result["model"] = self.name

        # Clip negative forecasts
        for col in ["point_forecast", "p10", "p50", "p90"]:
            result[col] = result[col].clip(lower=0)

        return result.reset_index(drop=True)


class ARIMAForecaster(BaseForecaster):
    """Auto-ARIMA via statsmodels."""

    def __init__(self, quantiles: List[float] = None, order: tuple = (1, 1, 1)):
        super().__init__(name="arima", quantiles=quantiles)
        self.order = order
        self._model = None
        self._fitted = None

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> "ARIMAForecaster":
        from statsmodels.tsa.arima.model import ARIMA

        logger.info("Training ARIMA{} model...", self.order)
        y = train_df[target_col].values.astype(float)
        self._model = ARIMA(y, order=self.order)
        self._fitted = self._model.fit()
        self.is_fitted = True
        logger.info("ARIMA training complete — AIC={:.2f}", self._fitted.aic)
        return self

    def predict(
        self,
        df: pd.DataFrame = None,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("ARIMA model not fitted")

        forecast = self._fitted.get_forecast(steps=horizon)
        mean = forecast.predicted_mean
        ci = forecast.conf_int(alpha=0.20)  # 80% CI → approximate P10/P90

        dates = pd.date_range(
            start=pd.Timestamp.today(), periods=horizon, freq="W-MON",
        )
        result = pd.DataFrame({
            "date": dates,
            "point_forecast": mean.clip(min=0),
            "p10": ci.iloc[:, 0].clip(min=0),
            "p90": ci.iloc[:, 1].clip(min=0),
            "p50": mean.clip(min=0),
            "model": self.name,
        })
        return result
