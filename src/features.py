"""Calendar, weather and lag features for 7-day-ahead forecasting."""
import numpy as np
import pandas as pd

# Fixed national holidays plus the two biggest festivals (dates from public holiday calendars)
DIWALI = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04",
          "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08"]
HOLI = ["2015-03-06", "2016-03-24", "2017-03-13", "2018-03-02", "2019-03-21", "2020-03-10", "2021-03-29",
        "2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04"]
LOCKDOWN = ("2020-03-25", "2020-05-31")
HORIZON = 7


def heat_index(temp_c, rh):
    """NOAA heat index ('feels-like' temperature) in deg C from air temperature and relative humidity."""
    F = temp_c * 9 / 5 + 32
    simple = 0.5 * (F + 61 + (F - 68) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * F + 10.14333127 * rh - 0.22475541 * F * rh - 0.00683783 * F * F
            - 0.05481717 * rh * rh + 0.00122874 * F * F * rh + 0.00085282 * F * rh * rh - 0.00000199 * F * F * rh * rh)
    out = np.where((simple + F) / 2 >= 80, full, simple)
    return (out - 32) * 5 / 9


def holidays(index: pd.DatetimeIndex) -> pd.DataFrame:
    h = pd.DataFrame(index=index)
    md = index.strftime("%m-%d")
    h["national_holiday"] = md.isin(["01-26", "08-15", "10-02"]).astype(int)
    h["diwali"] = index.isin(pd.to_datetime(DIWALI)).astype(int)
    h["holi"] = index.isin(pd.to_datetime(HOLI)).astype(int)
    h["lockdown"] = ((index >= LOCKDOWN[0]) & (index <= LOCKDOWN[1])).astype(int)
    return h


def make_features(df: pd.DataFrame, target: str = "india_gwh", region: str = "india") -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    y = df[target].interpolate(limit=3)            # fill short report gaps for lag building only
    lag = lambda k: y.shift(k)
    X["level"] = y.shift(HORIZON).rolling(28, min_periods=20).mean()     # recent demand level
    X["lag7_rel"] = lag(HORIZON) / X["level"]
    X["lag14_rel"] = lag(HORIZON + 7) / X["level"]
    X["last_year_rel"] = lag(364) / y.shift(364 + HORIZON).rolling(28, min_periods=20).mean()
    for v in ["tmax", "tmean", "rh", "rain"]:
        X[v] = df[f"{region}_{v}"]
    X["heat_index"] = heat_index(X["tmean"], X["rh"])                  # humid heat drives AC load
    X["cooling_deg"] = (X["heat_index"] - 24).clip(lower=0)
    X["heating_deg"] = (16 - X["tmean"]).clip(lower=0)
    X["dow"] = df.index.dayofweek
    X["sunday"] = (X["dow"] == 6).astype(int)
    doy = df.index.dayofyear
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X = X.join(holidays(df.index))
    X["target_rel"] = df[target] / X["level"]      # model predicts demand relative to recent level
    X["target"] = df[target]
    return X
