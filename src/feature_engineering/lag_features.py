import pandas as pd

def create_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["store_id", "item_id", "date"]).copy()
    grouped = df.groupby(["store_id", "item_id"])["sales"]
    df["lag_1"] = grouped.shift(1)
    df["lag_2"] = grouped.shift(2)
    df["lag_4"] = grouped.shift(4)
    df["lag_8"] = grouped.shift(8)
    return df
