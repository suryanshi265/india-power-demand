"""Train and compare forecasting models on a time-based split."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["lag7_rel", "lag14_rel", "last_year_rel", "tmax", "tmean", "rh", "rain", "heat_index", "cooling_deg",
            "heating_deg", "dow", "sunday", "doy_sin", "doy_cos", "national_holiday", "diwali", "holi", "lockdown"]


def mape(actual, pred) -> float:
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(np.mean(np.abs(actual - pred) / actual) * 100)


def split(X: pd.DataFrame, test_start: str):
    data = X.dropna(subset=FEATURES + ["target_rel"])
    return data[data.index < test_start], data[data.index >= test_start]


def fit_models(train: pd.DataFrame):
    models = {
        "Linear regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.04, max_leaf_nodes=31,
                                                           l2_regularization=1.0, random_state=42),
    }
    for m in models.values():
        m.fit(train[FEATURES], train["target_rel"])
    return models


def evaluate(models, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = pd.DataFrame(index=test.index)
    preds["actual"] = test["target"]
    preds["Same day last week"] = test["lag7_rel"] * test["level"]          # naive baseline
    for name, m in models.items():
        preds[name] = m.predict(test[FEATURES]) * test["level"]
    rows = [{"model": c, "MAPE_%": round(mape(preds["actual"], preds[c]), 2),
             "MAPE_summer_%": round(mape(preds.loc[preds.index.month.isin([4, 5, 6]), "actual"],
                                         preds.loc[preds.index.month.isin([4, 5, 6]), c]), 2)}
            for c in preds.columns if c != "actual"]
    return pd.DataFrame(rows).sort_values("MAPE_%"), preds
