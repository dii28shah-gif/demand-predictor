"""
External data source loaders:
  - OpenWeatherMap (weather)
  - Google Trends (search interest)
  - World Bank (economic indicators)

Each loader fetches data from its API and returns a DataFrame.
For demo / offline mode, synthetic data generators are included.
"""
from __future__ import annotations

import datetime as dt
from typing import List, Optional

import numpy as np
import pandas as pd
import requests
from loguru import logger
from sqlalchemy.orm import Session

from src.utils.config import settings
from src.database.models import WeatherData, TrendsData, EconomicData


# ═══════════════════════════════════════════════
# Weather Data Loader
# ═══════════════════════════════════════════════
class WeatherLoader:
    """Fetch weather data from OpenWeatherMap or generate synthetic."""

    def __init__(self):
        self.api_key = settings.data_sources.openweather.api_key
        self.base_url = settings.data_sources.openweather.base_url

    def fetch_historical(
        self,
        locations: List[str],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Attempt to fetch from API; fall back to synthetic."""
        if self.api_key and not self.api_key.startswith("$"):
            return self._fetch_from_api(locations, start_date, end_date)
        logger.warning("No OpenWeather API key — generating synthetic weather data")
        return self._generate_synthetic(locations, start_date, end_date)

    def _fetch_from_api(
        self, locations: List[str], start: str, end: str,
    ) -> pd.DataFrame:
        """Real API call (History API requires paid plan)."""
        rows = []
        for loc in locations:
            try:
                resp = requests.get(
                    f"{self.base_url}/weather",
                    params={"q": loc, "appid": self.api_key, "units": "metric"},
                    timeout=10,
                )
                resp.raise_for_status()
                data = resp.json()
                rows.append({
                    "location": loc,
                    "date": dt.date.today(),
                    "temperature_avg": data["main"]["temp"],
                    "temperature_min": data["main"]["temp_min"],
                    "temperature_max": data["main"]["temp_max"],
                    "humidity": data["main"]["humidity"],
                    "rainfall_mm": data.get("rain", {}).get("1h", 0),
                    "weather_event": data["weather"][0]["main"],
                    "weather_description": data["weather"][0]["description"],
                })
            except Exception as e:
                logger.error("Weather API error for {}: {}", loc, e)
        return pd.DataFrame(rows)

    @staticmethod
    def _generate_synthetic(
        locations: List[str], start: str, end: str,
    ) -> pd.DataFrame:
        """Generate realistic synthetic weather for development."""
        rng = np.random.default_rng(42)
        dates = pd.date_range(start, end, freq="W-MON")
        state_map = {
            "CA": "CA", "TX": "TX", "WI": "WI",
            "Los Angeles": "CA", "Houston": "TX", "Milwaukee": "WI",
        }
        rows = []
        for loc in locations:
            for d in dates:
                month = d.month
                # Temperature: sinusoidal by month + noise
                base_temp = 15 + 15 * np.sin((month - 4) * np.pi / 6)
                rows.append({
                    "location": loc,
                    "state_id": state_map.get(loc, ""),
                    "date": d.date(),
                    "temperature_avg": round(base_temp + rng.normal(0, 3), 1),
                    "temperature_min": round(base_temp - 5 + rng.normal(0, 2), 1),
                    "temperature_max": round(base_temp + 5 + rng.normal(0, 2), 1),
                    "rainfall_mm": round(max(0, rng.normal(10, 15)), 1),
                    "humidity": round(rng.uniform(30, 90), 1),
                    "weather_event": rng.choice(
                        ["Clear", "Rain", "Clouds", "Snow"], p=[0.5, 0.2, 0.25, 0.05],
                    ),
                    "weather_description": "synthetic data",
                })
        return pd.DataFrame(rows)

    def persist(self, df: pd.DataFrame, session: Session) -> int:
        """Bulk insert weather data into DB."""
        records = df.to_dict("records")
        session.bulk_insert_mappings(WeatherData, records)
        session.flush()
        logger.info("Persisted {} weather rows", len(records))
        return len(records)


# ═══════════════════════════════════════════════
# Google Trends Loader
# ═══════════════════════════════════════════════
class TrendsLoader:
    """Fetch Google Trends data or generate synthetic."""

    def __init__(self):
        self.geo = settings.data_sources.google_trends.geo
        self.timeframe = settings.data_sources.google_trends.timeframe

    def fetch(self, keywords: List[str]) -> pd.DataFrame:
        """Try pytrends; fall back to synthetic."""
        try:
            from pytrends.request import TrendReq

            pytrends = TrendReq(hl="en-US", tz=360)
            pytrends.build_payload(keywords, timeframe=self.timeframe, geo=self.geo)
            df = pytrends.interest_over_time()
            if df.empty:
                raise ValueError("Empty response")
            # Reshape
            df = df.drop(columns=["isPartial"], errors="ignore").reset_index()
            df = df.melt(id_vars=["date"], var_name="keyword", value_name="interest")
            df["geo"] = self.geo
            logger.info("Fetched {} rows from Google Trends", len(df))
            return df
        except Exception as e:
            logger.warning("Google Trends unavailable ({}); using synthetic", e)
            return self._generate_synthetic(keywords)

    @staticmethod
    def _generate_synthetic(keywords: List[str]) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.date_range("2023-01-01", periods=104, freq="W-MON")
        rows = []
        for kw in keywords:
            base = rng.uniform(20, 80)
            for d in dates:
                seasonal = 10 * np.sin((d.month - 1) * np.pi / 6)
                rows.append({
                    "keyword": kw,
                    "date": d.date(),
                    "interest": round(max(0, min(100, base + seasonal + rng.normal(0, 5))), 1),
                    "geo": "US",
                })
        return pd.DataFrame(rows)

    def persist(self, df: pd.DataFrame, session: Session) -> int:
        records = df.to_dict("records")
        session.bulk_insert_mappings(TrendsData, records)
        session.flush()
        logger.info("Persisted {} trends rows", len(records))
        return len(records)


# ═══════════════════════════════════════════════
# World Bank Economic Indicators Loader
# ═══════════════════════════════════════════════
class EconomicLoader:
    """Fetch World Bank indicators or generate synthetic."""

    def __init__(self):
        self.indicators = settings.data_sources.world_bank.indicators
        self.country = settings.data_sources.world_bank.country

    def fetch(self) -> pd.DataFrame:
        """Try wbgapi or fallback to synthetic."""
        try:
            import wbgapi as wb

            frames = []
            for name, code in self.indicators.items():
                data = wb.data.DataFrame(code, self.country, time=range(2015, 2025))
                data = data.T.reset_index()
                data.columns = ["year", "value"]
                data["indicator"] = name
                data["country"] = self.country
                frames.append(data)
            df = pd.concat(frames, ignore_index=True)
            df["date"] = pd.to_datetime(df["year"].astype(str) + "-01-01")
            df.drop(columns=["year"], inplace=True)
            logger.info("Fetched {} economic indicator rows", len(df))
            return df
        except Exception as e:
            logger.warning("World Bank API unavailable ({}); using synthetic", e)
            return self._generate_synthetic()

    def _generate_synthetic(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=260, freq="W-MON")
        rows = []
        indicator_vals = {
            "inflation": (3.0, 1.5),
            "fuel_price": (3.5, 0.5),
            "unemployment": (5.0, 1.0),
        }
        for name in self.indicators:
            mean, std = indicator_vals.get(name, (5.0, 1.0))
            for d in dates:
                rows.append({
                    "indicator": name,
                    "country": self.country,
                    "date": d.date(),
                    "value": round(max(0, rng.normal(mean, std)), 2),
                })
        return pd.DataFrame(rows)

    def persist(self, df: pd.DataFrame, session: Session) -> int:
        records = df.to_dict("records")
        session.bulk_insert_mappings(EconomicData, records)
        session.flush()
        logger.info("Persisted {} economic rows", len(records))
        return len(records)
