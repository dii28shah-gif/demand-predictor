import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_forecast(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    sum_true = np.sum(np.abs(y_true))
    wmape = np.sum(np.abs(y_true - y_pred)) / (sum_true if sum_true != 0 else 1)
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WMAPE": round(wmape, 4)
    }

def evaluate_probabilistic(y_true, p10, p90):
    coverage = np.mean((y_true >= p10) & (y_true <= p90)) * 100
    return {"Coverage (80% CI)": round(coverage, 2)}
