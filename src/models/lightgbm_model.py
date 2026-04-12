import lightgbm as lgb

def train_lightgbm(X_train, y_train):
    model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        verbosity=-1
    )
    model.fit(X_train, y_train)
    return model
