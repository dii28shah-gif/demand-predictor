"""
Machine-learning-based forecasters:
  - XGBoost (with quantile regression)
  - LightGBM (with quantile regression)
Both produce P10/P50/P90 forecasts natively.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster
from src.utils.config import settings


# ═══════════════════════════════════════════════
# Helper: prepare supervised dataset
# ═══════════════════════════════════════════════
def _prepare_xy(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]],
    date_col: str = "date",
):
    """Select features and split X/y."""
    exclude = {target_col, date_col, "item_id", "store_id", "dept_id",
               "cat_id", "state_id", "week_id", "weather_event",
               "weather_description"}
    if feature_cols is None:
        feature_cols = [c for c in df.columns
                        if c not in exclude
                        and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]]
    X = df[feature_cols].copy()
    y = df[target_col].values.astype(float)
    return X, y, feature_cols


# ═══════════════════════════════════════════════
# XGBoost Forecaster
# ═══════════════════════════════════════════════
class XGBoostForecaster(BaseForecaster):
    """XGBoost with quantile regression for probabilistic forecasts."""

    def __init__(self, quantiles: List[float] = None):
        super().__init__(name="xgboost", quantiles=quantiles)
        cfg = settings.models.xgboost
        self.n_estimators = cfg.n_estimators
        self.max_depth = cfg.max_depth
        self.learning_rate = cfg.learning_rate
        self.early_stopping_rounds = cfg.early_stopping_rounds
        self._models: Dict[float, object] = {}
        self._feature_cols: List[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> "XGBoostForecaster":
        import xgboost as xgb

        X_train, y_train, self._feature_cols = _prepare_xy(train_df, target_col, feature_cols)
        logger.info("Training XGBoost — {} features, {} rows", len(self._feature_cols), len(X_train))

        eval_set = []
        if val_df is not None:
            X_val, y_val, _ = _prepare_xy(val_df, target_col, self._feature_cols)
            eval_set = [(X_val, y_val)]

        for q in self.quantiles:
            logger.debug("  XGBoost quantile={}", q)
            model = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                objective="reg:quantileerror",
                quantile_alpha=q,
                tree_method="hist",
                random_state=42,
                n_jobs=-1,
            )
            fit_params = {}
            if eval_set:
                fit_params["eval_set"] = eval_set
                fit_params["verbose"] = False
            model.fit(X_train, y_train, **fit_params)
            self._models[q] = model

        self.is_fitted = True
        logger.info("XGBoost training complete — {} quantile models", len(self._models))
        return self

    def predict(
        self,
        df: pd.DataFrame,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("XGBoost model not fitted")

        X, _, _ = _prepare_xy(df, "sales", self._feature_cols)
        # Use last `horizon` rows if available
        X_pred = X.tail(horizon)

        result = pd.DataFrame()
        if "date" in df.columns:
            result["date"] = df["date"].tail(horizon).values
        else:
            result["date"] = pd.date_range(
                start=pd.Timestamp.today(), periods=horizon, freq="W-MON",
            )

        for q in self.quantiles:
            col = f"p{int(q*100)}"
            preds = self._models[q].predict(X_pred)
            result[col] = np.clip(preds, 0, None)

        result["point_forecast"] = result.get("p50", result.iloc[:, 1])
        result["model"] = self.name
        return result.reset_index(drop=True)

    def get_feature_importance(self) -> pd.DataFrame:
        """Return feature importance from the P50 model."""
        model = self._models.get(0.50) or list(self._models.values())[0]
        importance = model.feature_importances_
        return pd.DataFrame({
            "feature": self._feature_cols,
            "importance": importance,
        }).sort_values("importance", ascending=False)


# ═══════════════════════════════════════════════
# LightGBM Forecaster
# ═══════════════════════════════════════════════
class LightGBMForecaster(BaseForecaster):
    """LightGBM with quantile regression."""

    def __init__(self, quantiles: List[float] = None):
        super().__init__(name="lightgbm", quantiles=quantiles)
        cfg = settings.models.lightgbm
        self.n_estimators = cfg.n_estimators
        self.max_depth = cfg.max_depth
        self.learning_rate = cfg.learning_rate
        self.num_leaves = cfg.num_leaves
        self._models: Dict[float, object] = {}
        self._feature_cols: List[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs,
    ) -> "LightGBMForecaster":
        import lightgbm as lgb

        X_train, y_train, self._feature_cols = _prepare_xy(train_df, target_col, feature_cols)
        logger.info("Training LightGBM — {} features, {} rows", len(self._feature_cols), len(X_train))

        eval_set = []
        if val_df is not None:
            X_val, y_val, _ = _prepare_xy(val_df, target_col, self._feature_cols)
            eval_set = [(X_val, y_val)]

        for q in self.quantiles:
            logger.debug("  LightGBM quantile={}", q)
            model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                objective="quantile",
                alpha=q,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            fit_params = {}
            if eval_set:
                fit_params["eval_set"] = eval_set
            model.fit(X_train, y_train, **fit_params)
            self._models[q] = model

        self.is_fitted = True
        logger.info("LightGBM training complete — {} quantile models", len(self._models))
        return self

    def predict(
        self,
        df: pd.DataFrame,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("LightGBM model not fitted")

        X, _, _ = _prepare_xy(df, "sales", self._feature_cols)
        X_pred = X.tail(horizon)

        result = pd.DataFrame()
        if "date" in df.columns:
            result["date"] = df["date"].tail(horizon).values
        else:
            result["date"] = pd.date_range(
                start=pd.Timestamp.today(), periods=horizon, freq="W-MON",
            )

        for q in self.quantiles:
            col = f"p{int(q*100)}"
            preds = self._models[q].predict(X_pred)
            result[col] = np.clip(preds, 0, None)

        result["point_forecast"] = result.get("p50", result.iloc[:, 1])
        result["model"] = self.name
        return result.reset_index(drop=True)

    def get_feature_importance(self) -> pd.DataFrame:
        model = self._models.get(0.50) or list(self._models.values())[0]
        importance = model.feature_importances_
        return pd.DataFrame({
            "feature": self._feature_cols,
            "importance": importance,
        }).sort_values("importance", ascending=False)
