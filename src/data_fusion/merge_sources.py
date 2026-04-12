import pandas as pd

def convert_wide_to_long(sales: pd.DataFrame) -> pd.DataFrame:
    id_vars = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    keep_days = day_cols[-365:] if len(day_cols) > 365 else day_cols
    df_long = sales.melt(id_vars=id_vars, value_vars=keep_days, var_name="d", value_name="sales")
    return df_long

def merge_calendar(df_long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    df_long = df_long.merge(calendar[["d", "date", "wm_yr_wk"]], on="d", how="left")
    df_long["date"] = pd.to_datetime(df_long["date"])
    return df_long

def attach_price_features(df_weekly: pd.DataFrame, prices: pd.DataFrame = None) -> pd.DataFrame:
    if prices is None:
        df_weekly["sell_price"] = 10.0
        return df_weekly
    df_weekly = df_weekly.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df_weekly["sell_price"] = df_weekly.groupby("item_id")["sell_price"].transform(lambda x: x.fillna(x.median()))
    df_weekly["sell_price"] = df_weekly["sell_price"].fillna(10.0)
    return df_weekly
