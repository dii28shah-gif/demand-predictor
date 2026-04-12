import pandas as pd

def create_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    grouped = df.groupby(["store_id", "item_id"])["sales"]
    df["rolling_mean_4"] = grouped.shift(1).rolling(4).mean()
    df["rolling_std_4"] = grouped.shift(1).rolling(4).std()
    return df
