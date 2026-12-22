"""Load Grid-India (POSOCO) daily demand and Open-Meteo city weather into one daily table."""
import io
import pandas as pd

CITIES = ["Delhi", "Mumbai", "Chennai", "Kolkata", "Jaipur", "Lucknow", "Ahmedabad", "Hyderabad", "Bengaluru"]
REGIONS = ["NR", "WR", "SR", "ER", "NER"]


def load_power(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["yyyymmdd"].astype(int).astype(str), format="%Y%m%d")
    keep = {"India: EnergyMet": "india_gwh", "India: MaximumDemand": "india_peak_mw",
            "India: SolarGen": "india_solar_gwh", "India: WindGen": "india_wind_gwh",
            "Delhi: EnergyMet": "delhi_gwh"}
    keep.update({f"{r}: EnergyMet": f"{r.lower()}_gwh" for r in REGIONS})
    out = d.set_index("date")[list(keep)].rename(columns=keep)
    out = out.asfreq("D")                      # missing report days become NaN rows
    return out


def load_weather(path: str) -> pd.DataFrame:
    """Open-Meteo multi-location CSV: a location table, a blank line, then the daily data."""
    text = open(path, encoding="utf-8").read()
    daily = text[text.index("location_id,time"):]
    w = pd.read_csv(io.StringIO(daily))
    w.columns = ["loc", "date", "tmax", "tmean", "rh", "rain"]
    w["date"] = pd.to_datetime(w["date"])
    w["city"] = w["loc"].map(dict(enumerate(CITIES)))
    wide = w.pivot(index="date", columns="city", values=["tmax", "tmean", "rh", "rain"])
    out = pd.DataFrame(index=wide.index)
    for v in ["tmax", "tmean", "rh", "rain"]:
        out[f"india_{v}"] = wide[v].mean(axis=1)          # simple average of 9 large cities
        out[f"delhi_{v}"] = wide[(v, "Delhi")]
    return out


def build(power_path: str, weather_path: str) -> pd.DataFrame:
    df = load_power(power_path).join(load_weather(weather_path), how="left")
    return df.loc["2015-01-01":]
