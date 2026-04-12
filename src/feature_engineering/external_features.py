import numpy as np
import pandas as pd

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    return df

def generate_external_proxy_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    np.random.seed(42)
    df["temperature_celsius"] = 15 + 10 * np.sin(df["weekofyear"] / 52 * 2 * np.pi) + np.random.normal(0, 2, len(df))
    df["precipitation_mm"] = np.random.exponential(5, len(df))
    df["severe_weather_event"] = (df["precipitation_mm"] > 15).astype(int)
    df["google_trends_index"] = (50 + 20 * np.cos(df["weekofyear"] / 52 * 2 * np.pi) + np.random.normal(0, 5, len(df))).clip(0, 100)
    df["consumer_confidence_index"] = 100 + np.cumsum(np.random.normal(0, 0.5, len(df)))
    df["unemployment_rate"] = 5.0 + np.cumsum(np.random.normal(0, 0.05, len(df)))
    df["disruption_score"] = 0
    return df
