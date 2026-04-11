"""
Feature engineering module:
  - Lag features
  - Rolling statistics
  - Seasonal / calendar features
  - Cross-source feature merge (weather, trends, economic)
  - Target encoding for categorical variables
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings


class FeatureEngineer:
    """Build an enriched feature matrix from multi-source data."""

    def __init__(
        self,
        target_col: str = "sales",
        date_col: str = "date",
        group_cols: List[str] = None,
    ):
        self.target_col = target_col
        self.date_col = date_col
        self.group_cols = group_cols or ["item_id", "store_id"]
        self.cfg = settings.feature_engineering

    # ──────────────────────────────────────────
    # Lag features
    # ──────────────────────────────────────────
    def add_lag_features(
        self, df: pd.DataFrame, lags: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """Create lag features for the target variable."""
        lags = lags or self.cfg.lag_periods
        df = df.sort_values(self.group_cols + [self.date_col])
        for lag in lags:
            col_name = f"lag_{lag}"
            df[col_name] = df.groupby(self.group_cols)[self.target_col].shift(lag)
            logger.debug("Added lag feature: {}", col_name)
        return df

    # ──────────────────────────────────────────
    # Rolling statistics
    # ──────────────────────────────────────────
    def add_rolling_features(
        self, df: pd.DataFrame, windows: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        """Rolling mean, std, min, max for each window."""
        windows = windows or self.cfg.rolling_windows
        df = df.sort_values(self.group_cols + [self.date_col])
        for w in windows:
            grp = df.groupby(self.group_cols)[self.target_col]
            df[f"rolling_mean_{w}"] = grp.transform(lambda x: x.rolling(w, min_periods=1).mean())
            df[f"rolling_std_{w}"] = grp.transform(lambda x: x.rolling(w, min_periods=1).std())
            df[f"rolling_min_{w}"] = grp.transform(lambda x: x.rolling(w, min_periods=1).min())
            df[f"rolling_max_{w}"] = grp.transform(lambda x: x.rolling(w, min_periods=1).max())
            logger.debug("Added rolling features: window={}", w)
        return df

    # ──────────────────────────────────────────
    # Calendar / seasonal features
    # ──────────────────────────────────────────
    def add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based features from the date column."""
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        df["year"] = df[self.date_col].dt.year
        df["month"] = df[self.date_col].dt.month
        df["week_of_year"] = df[self.date_col].dt.isocalendar().week.astype(int)
        df["day_of_year"] = df[self.date_col].dt.dayofyear
        df["quarter"] = df[self.date_col].dt.quarter

        # Cyclical encoding for month and week
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
        df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

        logger.debug("Added calendar features")
        return df

    # ──────────────────────────────────────────
    # Price features
    # ──────────────────────────────────────────
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Price-derived features."""
        df = df.copy()
        if "sell_price" not in df.columns:
            return df

        grp = df.groupby(self.group_cols)["sell_price"]
        df["price_change"] = grp.transform(lambda x: x.pct_change())
        df["price_rolling_mean_4"] = grp.transform(lambda x: x.rolling(4, min_periods=1).mean())
        df["price_relative"] = df["sell_price"] / df["price_rolling_mean_4"].replace(0, np.nan)
        df["price_change"].fillna(0, inplace=True)
        df["price_relative"].fillna(1, inplace=True)
        logger.debug("Added price features")
        return df

    # ──────────────────────────────────────────
    # Merge external sources
    # ──────────────────────────────────────────
    def merge_weather(
        self,
        df: pd.DataFrame,
        weather_df: pd.DataFrame,
        on_state: bool = True,
    ) -> pd.DataFrame:
        """Merge weekly weather data."""
        weather_df = weather_df.copy()
        weather_df["date"] = pd.to_datetime(weather_df["date"])

        weather_cols = [
            "temperature_avg", "temperature_min", "temperature_max",
            "rainfall_mm", "humidity",
        ]
        existing = [c for c in weather_cols if c in weather_df.columns]

        if on_state and "state_id" in df.columns and "state_id" in weather_df.columns:
            merge_key = ["state_id", "date"]
        else:
            merge_key = ["date"]

        # Aggregate weather to weekly if daily
        agg = {c: "mean" for c in existing}
        if "weather_event" in weather_df.columns:
            agg["weather_event"] = "first"

        grp_cols = [c for c in merge_key if c != "date"]
        weather_weekly = (
            weather_df.set_index("date")
            .groupby(grp_cols)
            .resample("W-MON")[existing]
            .agg("mean")
            .reset_index()
            if grp_cols
            else weather_df.set_index("date")
            .resample("W-MON")[existing]
            .agg("mean")
            .reset_index()
        )

        df = df.merge(weather_weekly, on=merge_key, how="left", suffixes=("", "_weather"))
        logger.info("Merged weather features — {} cols added", len(existing))
        return df

    def merge_trends(
        self,
        df: pd.DataFrame,
        trends_df: pd.DataFrame,
        keyword_col: str = "keyword",
    ) -> pd.DataFrame:
        """Pivot trends keywords and merge on date."""
        trends_df = trends_df.copy()
        trends_df["date"] = pd.to_datetime(trends_df["date"])

        # Pivot keywords to columns
        pivoted = trends_df.pivot_table(
            index="date", columns=keyword_col, values="interest", aggfunc="mean",
        ).reset_index()
        pivoted.columns = ["date"] + [f"trend_{c}" for c in pivoted.columns[1:]]

        df = df.merge(pivoted, on="date", how="left")
        logger.info("Merged trends features — {} keywords", len(pivoted.columns) - 1)
        return df

    def merge_economic(
        self,
        df: pd.DataFrame,
        econ_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Pivot economic indicators and merge on date."""
        econ_df = econ_df.copy()
        econ_df["date"] = pd.to_datetime(econ_df["date"])

        pivoted = econ_df.pivot_table(
            index="date", columns="indicator", values="value", aggfunc="mean",
        ).reset_index()
        pivoted.columns = ["date"] + [f"econ_{c}" for c in pivoted.columns[1:]]

        # Forward-fill economic indicators (reported less frequently)
        for col in pivoted.columns[1:]:
            pivoted[col] = pivoted[col].ffill()

        df = df.merge(pivoted, on="date", how="left")
        for col in [c for c in df.columns if c.startswith("econ_")]:
            df[col] = df[col].ffill().bfill()

        logger.info("Merged economic features — {} indicators", len(pivoted.columns) - 1)
        return df

    # ──────────────────────────────────────────
    # Full pipeline
    # ──────────────────────────────────────────
    def build_features(
        self,
        sales_df: pd.DataFrame,
        weather_df: Optional[pd.DataFrame] = None,
        trends_df: Optional[pd.DataFrame] = None,
        econ_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Run the complete feature engineering pipeline."""
        logger.info("Starting feature engineering — {} rows", len(sales_df))

        df = self.add_lag_features(sales_df)
        df = self.add_rolling_features(df)
        df = self.add_calendar_features(df)
        df = self.add_price_features(df)

        if weather_df is not None and not weather_df.empty:
            df = self.merge_weather(df, weather_df)
        if trends_df is not None and not trends_df.empty:
            df = self.merge_trends(df, trends_df)
        if econ_df is not None and not econ_df.empty:
            df = self.merge_economic(df, econ_df)

        # Drop rows with NaN from lag/rolling creation
        initial_len = len(df)
        df.dropna(subset=[self.target_col], inplace=True)

        logger.info(
            "Feature engineering complete — {} features, {} rows (dropped {})",
            len(df.columns), len(df), initial_len - len(df),
        )
        return df
