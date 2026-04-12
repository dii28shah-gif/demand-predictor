import pandas as pd

def estimate_inventory_impact(pred_df: pd.DataFrame):
    pred_df = pred_df.copy()
    pred_df["safety_stock"] = (pred_df["p90"] - pred_df["p50"]).clip(lower=0)
    pred_df["stockout_risk_score"] = ((pred_df["p90"] - pred_df["p10"]) / pred_df["p50"].clip(lower=1)).round(2)
    pred_df["carrying_cost"] = pred_df["safety_stock"] * 1.5
    return pred_df
