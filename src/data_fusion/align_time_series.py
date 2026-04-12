import pandas as pd

def build_weekly_sales(df_long: pd.DataFrame) -> pd.DataFrame:
    df_weekly = (
        df_long.groupby(
            ["state_id", "store_id", "item_id", "wm_yr_wk", pd.Grouper(key="date", freq="W")]
        )["sales"]
        .sum()
        .reset_index()
    )
    return df_weekly
