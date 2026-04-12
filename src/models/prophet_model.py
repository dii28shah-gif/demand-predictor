import pandas as pd
from prophet import Prophet

def run_prophet(df: pd.DataFrame, item_id: str, periods=10):
    temp = df[df["item_id"] == item_id][["date", "sales"]].copy()
    temp.columns = ["ds", "y"]
    model = Prophet()
    model.fit(temp)
    future = model.make_future_dataframe(periods=periods, freq="W")
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
