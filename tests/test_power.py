import numpy as np
import pandas as pd
from src.features import heat_index, holidays, make_features
from src.model import mape


def test_mape():
    assert mape([100, 200], [110, 180]) == 10.0


def test_heat_index_rises_with_humidity():
    dry, humid = heat_index(np.array([32.0]), np.array([30.0])), heat_index(np.array([32.0]), np.array([80.0]))
    assert humid[0] > dry[0] > 30


def test_holidays():
    h = holidays(pd.DatetimeIndex(["2026-01-26", "2026-11-08", "2026-03-04", "2026-03-05"]))
    assert h["national_holiday"].tolist() == [1, 0, 0, 0]
    assert h["diwali"].tolist() == [0, 1, 0, 0] and h["holi"].tolist() == [0, 0, 1, 0]


def test_features_use_only_past_demand():
    idx = pd.date_range("2020-01-01", periods=500, freq="D")
    df = pd.DataFrame({"india_gwh": np.arange(500, dtype=float) + 1000}, index=idx)
    for v in ["tmax", "tmean", "rh", "rain"]:
        df[f"india_{v}"] = 25.0
    X = make_features(df)
    # the most recent demand the model sees for day t is from day t-7
    t = idx[100]
    assert X.loc[t, "lag7_rel"] * X.loc[t, "level"] == df.loc[idx[93], "india_gwh"]
