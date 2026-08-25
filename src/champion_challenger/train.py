from sklearn.ensemble import RandomForestClassifier

DEFAULT_PARAMS = {"n_estimators": 100, "max_depth": None, "random_state": 42}


def train_model(X_train, y_train, **hyperparams) -> RandomForestClassifier:
    params = {**DEFAULT_PARAMS, **hyperparams}
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    return model
