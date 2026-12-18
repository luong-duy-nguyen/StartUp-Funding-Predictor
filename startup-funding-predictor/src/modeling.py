"""Models for the funding predictor.

Plain English: every model gets the same inputs and is scored the same way,
so the comparison is fair. A "pipeline" bundles the data prep (turning
categories into 0/1 columns) with the model, so the exact same prep is
applied to training data, test data and app inputs.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["market", "country_code", "region"]
NUMERIC = ["founded_year", "funding_rounds"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "log_funding"


def make_preprocessor(numeric=NUMERIC):
    return ColumnTransformer([
        ("cats", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("nums", "passthrough", numeric),
    ])


def make_models(random_state=42, numeric=NUMERIC):
    """Return the three models we compare, each wrapped in a pipeline."""
    return {
        "Baseline (always guess the average)": Pipeline([
            ("prep", make_preprocessor(numeric)), ("model", DummyRegressor(strategy="mean"))]),
        "Linear regression": Pipeline([
            ("prep", make_preprocessor(numeric)), ("model", LinearRegression())]),
        "Random forest": Pipeline([
            ("prep", make_preprocessor(numeric)),
            ("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                            random_state=random_state, n_jobs=-1))]),
    }


def evaluate(model, X_test, y_test):
    """RMSE and R² on the log10 scale, plus the typical 'off by' factor in dollars."""
    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    return {
        "RMSE (log10 $)": round(rmse, 3),
        "R²": round(float(r2_score(y_test, pred)), 3),
        "Typical miss (x times)": round(10 ** rmse, 1),
    }


def forest_importance(pipeline, top=15):
    """Feature importance from a fitted random-forest pipeline, grouped by original column."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipeline.named_steps["model"].feature_importances_, index=names)
    grouped = imp.groupby(lambda n: n.split("__", 1)[1].rsplit("_", 1)[0]
                          if n.startswith("cats__") else n.split("__", 1)[1]).sum()
    detail = imp.sort_values(ascending=False).head(top)
    detail.index = [n.split("__", 1)[1] for n in detail.index]
    return grouped.sort_values(ascending=False), detail
