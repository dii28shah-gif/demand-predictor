"""
M5 Dataset loader — reads Kaggle M5 CSVs and persists to DB.
Handles the large sales matrix by melting into long format.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger
from sqlalchemy.orm import Session

from src.utils.config import settings, PROJECT_ROOT
from src.utils.metrics import PIPELINE_ROWS_PROCESSED
from src.database.models import SalesData


class M5Loader:
    """Loads the M5 Forecasting competition data into the database."""

    def __init__(self):
        cfg = settings.data_sources.m5_dataset
        self.sales_path = PROJECT_ROOT / cfg.sales_path
        self.calendar_path = PROJECT_ROOT / cfg.calendar_path
        self.prices_path = PROJECT_ROOT / cfg.prices_path

    # ───────── helpers ────────────────────────
    def _load_calendar(self) -> pd.DataFrame:
        """Load calendar.csv and parse dates."""
        logger.info("Loading calendar from {}", self.calendar_path)
        cal = pd.read_csv(self.calendar_path, parse_dates=["date"])
        return cal

    def _load_prices(self) -> pd.DataFrame:
        """Load sell_prices.csv."""
        logger.info("Loading prices from {}", self.prices_path)
        return pd.read_csv(self.prices_path)

    # ───────── main ───────────────────────────
    def load(
        self,
        session: Session,
        max_items: Optional[int] = None,
        sample_stores: Optional[list[str]] = None,
    ) -> int:
        """
        Read, melt, enrich, and persist sales data.

        Args:
            session: SQLAlchemy session.
            max_items: Cap number of unique items (for dev/testing).
            sample_stores: List of store_ids to keep (optional).

        Returns:
            Number of rows ingested.
        """
        logger.info("Loading M5 sales data from {}", self.sales_path)
        sales_wide = pd.read_csv(self.sales_path)

        # Optional subsampling
        if sample_stores:
            sales_wide = sales_wide[sales_wide["store_id"].isin(sample_stores)]
        if max_items:
            unique_items = sales_wide["item_id"].unique()[:max_items]
            sales_wide = sales_wide[sales_wide["item_id"].isin(unique_items)]

        # Identify id columns vs day columns
        id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        day_cols = [c for c in sales_wide.columns if c.startswith("d_")]

        # Melt wide → long
        logger.info("Melting {} items × {} days", len(sales_wide), len(day_cols))
        sales_long = sales_wide.melt(
            id_vars=id_cols, value_vars=day_cols,
            var_name="d", value_name="sales",
        )

        # Merge with calendar for actual dates
        calendar = self._load_calendar()
        day_to_date = calendar[["d", "date", "wm_yr_wk"]].drop_duplicates()
        sales_long = sales_long.merge(day_to_date, on="d", how="left")

        # Merge with prices
        prices = self._load_prices()
        sales_long = sales_long.merge(
            prices,
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left",
        )

        # Compute derived columns
        sales_long["revenue"] = sales_long["sales"] * sales_long["sell_price"].fillna(0)
        sales_long["week_id"] = sales_long["date"].dt.isocalendar().week.astype(str)

        # Drop helper columns
        sales_long.drop(columns=["id", "d", "wm_yr_wk"], inplace=True, errors="ignore")

        # Persist to database
        logger.info("Persisting {} rows to sales_data table", len(sales_long))
        records = sales_long.to_dict("records")

        batch_size = 10_000
        total = 0
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            session.bulk_insert_mappings(SalesData, batch)
            session.flush()
            total += len(batch)
            PIPELINE_ROWS_PROCESSED.labels(stage="m5_ingest").inc(len(batch))
            logger.debug("  inserted {}/{}", total, len(records))

        logger.info("M5 ingestion complete — {} rows", total)
        return total


    def load_as_dataframe(
        self,
        max_items: Optional[int] = None,
        sample_stores: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """
        Load M5 data as a pandas DataFrame (for notebook / pipeline use)
        without writing to DB.
        """
        sales_wide = pd.read_csv(self.sales_path)
        if sample_stores:
            sales_wide = sales_wide[sales_wide["store_id"].isin(sample_stores)]
        if max_items:
            unique_items = sales_wide["item_id"].unique()[:max_items]
            sales_wide = sales_wide[sales_wide["item_id"].isin(unique_items)]

        id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
        day_cols = [c for c in sales_wide.columns if c.startswith("d_")]

        sales_long = sales_wide.melt(
            id_vars=id_cols, value_vars=day_cols,
            var_name="d", value_name="sales",
        )

        calendar = self._load_calendar()
        day_to_date = calendar[["d", "date", "wm_yr_wk"]].drop_duplicates()
        sales_long = sales_long.merge(day_to_date, on="d", how="left")

        prices = self._load_prices()
        sales_long = sales_long.merge(
            prices, on=["store_id", "item_id", "wm_yr_wk"], how="left",
        )
        sales_long["revenue"] = sales_long["sales"] * sales_long["sell_price"].fillna(0)
        sales_long.drop(columns=["id", "d", "wm_yr_wk"], inplace=True, errors="ignore")
        return sales_long
