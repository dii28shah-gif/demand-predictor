import pandas as pd
import lightgbm as lgb

def train_quantile_models(X_train, y_train):
    q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.1, n_estimators=100, max_depth=6, verbosity=-1)
    q50 = lgb.LGBMRegressor(objective="quantile", alpha=0.5, n_estimators=100, max_depth=6, verbosity=-1)
    q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.9, n_estimators=100, max_depth=6, verbosity=-1)

    q10.fit(X_train, y_train)
    q50.fit(X_train, y_train)
    q90.fit(X_train, y_train)

    return q10, q50, q90

def predict_quantiles(q10, q50, q90, X_test):
    return pd.DataFrame({
        "p10": q10.predict(X_test),
        "p50": q50.predict(X_test),
        "p90": q90.predict(X_test)
    })
