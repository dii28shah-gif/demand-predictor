import pandas as pd

def apply_scenario(
    df: pd.DataFrame,
    price_increase_pct: float = 0.0,
    disruption_weeks: int = 0,
    competitor_promo: int = 0,
    weather_severity: float = 0.0
) -> pd.DataFrame:
    scenario_df = df.copy()

    if price_increase_pct > 0:
        scenario_df["sell_price"] = scenario_df["sell_price"] * (1 + price_increase_pct / 100)

    if disruption_weeks > 0:
        scenario_df["disruption_score"] = scenario_df["disruption_score"] + disruption_weeks

    if competitor_promo == 1:
        scenario_df["google_trends_index"] = scenario_df["google_trends_index"] - 15

    if weather_severity > 0:
        scenario_df["severe_weather_event"] = 1
        scenario_df["precipitation_mm"] = scenario_df["precipitation_mm"] + weather_severity * 10
        scenario_df["consumer_confidence_index"] = scenario_df["consumer_confidence_index"] - (weather_severity * 5)

    return scenario_df
