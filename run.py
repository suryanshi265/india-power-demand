"""India power demand: insights + week-ahead forecasting.

Usage: python run.py --power data/POSOCO_data.csv --weather data/open_meteo_9_cities.csv
"""
import argparse
import json
import os
import pandas as pd
from src.data import build
from src.features import make_features
from src.model import split, fit_models, evaluate
from src import insights as ins

TEST_START = "2025-01-01"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", required=True)
    ap.add_argument("--weather", required=True)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = build(a.power, a.weather)
    yr = ins.yearly(df)
    s, slope, intercept, corr = ins.temp_sensitivity(df, "delhi")
    _, slope_india, _, corr_india = ins.temp_sensitivity(df, "india")
    eff = ins.calendar_effects(df)
    prof = ins.regional_season(df)

    X = make_features(df)
    train, test = split(X, TEST_START)
    models = fit_models(train)
    scores, preds = evaluate(models, test)
    print(scores.to_string(index=False))
    from sklearn.inspection import permutation_importance
    from src.model import FEATURES
    pi = permutation_importance(models["Gradient boosting"], test[FEATURES], test["target_rel"],
                                n_repeats=5, random_state=0, scoring="neg_mean_absolute_error")
    groups = {"Recent demand (lags)": ["lag7_rel", "lag14_rel", "last_year_rel"],
              "Weather": ["tmax", "tmean", "rh", "rain", "heat_index", "cooling_deg", "heating_deg"],
              "Calendar & festivals": ["dow", "sunday", "doy_sin", "doy_cos", "national_holiday", "diwali", "holi", "lockdown"]}
    imp = pd.Series(pi.importances_mean, index=FEATURES)
    drivers = pd.Series({g: imp[c].clip(lower=0).sum() for g, c in groups.items()})
    drivers = (drivers / drivers.sum() * 100).round(0)
    print(drivers)

    ins.chart_history(df, a.out)
    ins.chart_temperature(s, slope, intercept, corr, a.out)
    ins.chart_calendar(eff, a.out)
    ins.chart_forecast(preds, a.out)
    ins.chart_solar(yr, a.out)
    ins.chart_regions(prof, a.out)

    with pd.ExcelWriter(os.path.join(a.out, "power_insights.xlsx")) as xw:
        yr.to_excel(xw, sheet_name="yearly")
        scores.to_excel(xw, sheet_name="model_accuracy", index=False)
        eff.to_frame("effect_%").to_excel(xw, sheet_name="calendar_effects")
        prof.to_excel(xw, sheet_name="regional_seasonality")
        drivers.to_frame("share_of_importance_%").to_excel(xw, sheet_name="forecast_drivers")
        preds.round(1).to_excel(xw, sheet_name="test_forecasts")
    summary = {"train": f"{train.index.min():%Y-%m-%d} to {train.index.max():%Y-%m-%d}",
               "test": f"{test.index.min():%Y-%m-%d} to {test.index.max():%Y-%m-%d}",
               "delhi_pct_per_degC_feels_like": round(slope, 2), "delhi_corr": corr,
               "india_pct_per_degC_feels_like": round(slope_india, 2), "india_corr": corr_india,
               "lockdown_april2020_vs_2019_%": ins.lockdown_drop(df),
               "calendar_effects_%": eff.to_dict(), "forecast_drivers_%": drivers.to_dict(), "scores": scores.to_dict("records")}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))
    print(yr.to_string())


if __name__ == "__main__":
    main()
