"""
Data preprocessing pipeline:
  - Missing value imputation
  - Outlier detection & clipping
  - Time alignment (daily → weekly aggregation)
  - Data drift detection (PSI)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats

from src.utils.metrics import DATA_DRIFT_SCORE


class DataPreprocessor:
    """Clean and align raw data for feature engineering."""

    def __init__(
        self,
        target_col: str = "sales",
        date_col: str = "date",
        freq: str = "W-MON",
    ):
        self.target_col = target_col
        self.date_col = date_col
        self.freq = freq
        self._reference_distributions: dict = {}

    # ──────────────────────────────────────────
    # 1. Missing Values
    # ──────────────────────────────────────────
    def fill_missing(
        self,
        df: pd.DataFrame,
        numeric_strategy: str = "median",
        categorical_strategy: str = "mode",
    ) -> pd.DataFrame:
        """Impute missing values."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols = df.select_dtypes(include=["object", "category"]).columns

        for col in numeric_cols:
            if df[col].isna().any():
                if numeric_strategy == "median":
                    df[col].fillna(df[col].median(), inplace=True)
                elif numeric_strategy == "mean":
                    df[col].fillna(df[col].mean(), inplace=True)
                elif numeric_strategy == "zero":
                    df[col].fillna(0, inplace=True)
                elif numeric_strategy == "ffill":
                    df[col].fillna(method="ffill", inplace=True)
                    df[col].fillna(method="bfill", inplace=True)

        for col in cat_cols:
            if df[col].isna().any():
                df[col].fillna(df[col].mode().iloc[0] if len(df[col].mode()) > 0 else "unknown", inplace=True)

        missing_after = df.isna().sum().sum()
        logger.info("Missing values after fill: {}", missing_after)
        return df

    # ──────────────────────────────────────────
    # 2. Outlier Detection & Clipping
    # ──────────────────────────────────────────
    def clip_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "iqr",
        factor: float = 3.0,
    ) -> pd.DataFrame:
        """Clip outliers using IQR or z-score."""
        df = df.copy()
        if columns is None:
            columns = [self.target_col]

        for col in columns:
            if col not in df.columns:
                continue
            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - factor * iqr
                upper = q3 + factor * iqr
            elif method == "zscore":
                mean, std = df[col].mean(), df[col].std()
                lower = mean - factor * std
                upper = mean + factor * std
            else:
                continue

            n_clipped = ((df[col] < lower) | (df[col] > upper)).sum()
            df[col] = df[col].clip(lower=lower, upper=upper)
            logger.info("Clipped {} outliers in '{}' [{:.1f}, {:.1f}]", n_clipped, col, lower, upper)

        return df

    # ──────────────────────────────────────────
    # 3. Time Alignment (→ Weekly)
    # ──────────────────────────────────────────
    def aggregate_to_weekly(
        self,
        df: pd.DataFrame,
        group_cols: List[str],
        agg_map: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Resample daily data to weekly frequency."""
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])

        if agg_map is None:
            agg_map = {
                self.target_col: "sum",
                "sell_price": "mean",
                "revenue": "sum",
            }
        # Keep only columns that exist
        agg_map = {k: v for k, v in agg_map.items() if k in df.columns}

        df.set_index(self.date_col, inplace=True)
        grouped = df.groupby(group_cols)
        weekly = grouped.resample(self.freq)[list(agg_map.keys())].agg(agg_map)
        weekly.reset_index(inplace=True)

        logger.info(
            "Aggregated to weekly: {} → {} rows",
            len(df), len(weekly),
        )
        return weekly

    # ──────────────────────────────────────────
    # 4. Data Drift Detection (PSI)
    # ──────────────────────────────────────────
    def compute_psi(
        self,
        reference: pd.Series,
        current: pd.Series,
        n_bins: int = 10,
    ) -> float:
        """Population Stability Index between two distributions."""
        eps = 1e-6
        breakpoints = np.linspace(
            min(reference.min(), current.min()),
            max(reference.max(), current.max()),
            n_bins + 1,
        )
        ref_hist, _ = np.histogram(reference, bins=breakpoints)
        cur_hist, _ = np.histogram(current, bins=breakpoints)

        ref_pct = ref_hist / (ref_hist.sum() + eps)
        cur_pct = cur_hist / (cur_hist.sum() + eps)

        psi = np.sum((cur_pct - ref_pct) * np.log((cur_pct + eps) / (ref_pct + eps)))
        return float(psi)

    def detect_drift(
        self,
        df: pd.DataFrame,
        columns: List[str],
        split_date: str,
        threshold: float = 0.2,
    ) -> dict:
        """Compare feature distributions before/after a date."""
        df = df.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        ref = df[df[self.date_col] < split_date]
        cur = df[df[self.date_col] >= split_date]

        results = {}
        for col in columns:
            if col not in df.columns:
                continue
            psi = self.compute_psi(ref[col].dropna(), cur[col].dropna())
            drift = psi > threshold
            results[col] = {"psi": round(psi, 4), "drift_detected": drift}
            DATA_DRIFT_SCORE.labels(feature=col).set(psi)
            if drift:
                logger.warning("Data drift detected for '{}': PSI={:.4f}", col, psi)

        return results

    # ──────────────────────────────────────────
    # Full pipeline
    # ──────────────────────────────────────────
    def run(
        self,
        df: pd.DataFrame,
        group_cols: List[str] = ["item_id", "store_id"],
    ) -> pd.DataFrame:
        """Run complete preprocessing pipeline."""
        logger.info("Starting preprocessing pipeline — {} rows", len(df))
        df = self.fill_missing(df)
        df = self.clip_outliers(df)
        df = self.aggregate_to_weekly(df, group_cols=group_cols)
        logger.info("Preprocessing complete — {} rows", len(df))
        return df
