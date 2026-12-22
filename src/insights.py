"""Business insights and charts."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .features import DIWALI, HOLI, heat_index

NAVY, BLUE, ORANGE, RED, GREY, GREEN = "#1B2A4A", "#1F6FEB", "#F28C28", "#D9534F", "#9AA4B2", "#2E9E5B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12})


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)


def yearly(df):
    y = df.groupby(df.index.year).agg(avg_daily_gwh=("india_gwh", "mean"), peak_mw=("india_peak_mw", "max"),
                                      solar_gwh=("india_solar_gwh", "mean"), days=("india_gwh", "count"))
    y["growth_%"] = y["avg_daily_gwh"].pct_change() * 100
    y["solar_share_%"] = y["solar_gwh"] / y["avg_daily_gwh"] * 100
    return y.round(1)


def temp_sensitivity(df, region="delhi"):
    """Mar-Oct demand vs 'feels-like' temperature (heat index of daily mean temp + humidity),
    with each year's growth removed by dividing by that year's average."""
    s = df[df.index.month.isin(range(3, 11))].dropna(subset=[f"{region}_gwh", f"{region}_tmean"]).copy()
    s["rel"] = s[f"{region}_gwh"] / s.groupby(s.index.year)[f"{region}_gwh"].transform("mean")
    s["feels"] = heat_index(s[f"{region}_tmean"], s[f"{region}_rh"])
    slope, intercept = np.polyfit(s["feels"], s["rel"], 1)
    corr = {"max_temp": s["rel"].corr(s[f"{region}_tmax"]), "feels_like": s["rel"].corr(s["feels"])}
    return s, slope * 100, intercept, {k: round(v, 2) for k, v in corr.items()}


def calendar_effects(df):
    y = df["india_gwh"]
    ref = y.rolling(15, center=True, min_periods=10).median()        # typical level around each day
    rel = (y / ref - 1) * 100
    dow = rel.groupby(df.index.dayofweek).mean()
    eff = {"Sunday": dow[6], "Saturday": dow[5],
           "Holi": rel[rel.index.isin(pd.to_datetime(HOLI))].mean(),
           "Diwali": rel[rel.index.isin(pd.to_datetime(DIWALI))].mean(),
           "Independence Day": rel[(rel.index.month == 8) & (rel.index.day == 15)].mean()}
    return pd.Series(eff).round(1)


def lockdown_drop(df):
    a20 = df.loc["2020-04-01":"2020-04-30", "india_gwh"].mean()
    a19 = df.loc["2019-04-01":"2019-04-30", "india_gwh"].mean()
    return round((a20 / a19 - 1) * 100, 1)


def regional_season(df):
    m = pd.DataFrame({r.upper(): df[f"{r}_gwh"] for r in ["nr", "wr", "sr", "er", "ner"]})
    m = m.loc["2022":"2025"]
    prof = m.groupby(m.index.month).mean()
    return (prof / prof.mean() * 100).round(0)


# ---------------- charts ----------------
def chart_history(df, out):
    y = df["india_gwh"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(y.index, y, color=GREY, lw=0.5, alpha=0.7, label="Daily")
    ax.plot(y.index, y.rolling(30, min_periods=20).mean(), color=NAVY, lw=1.8, label="30-day average")
    ax.annotate("COVID lockdown\nApr 2020", xy=(pd.Timestamp("2020-04-10"), 2700), xytext=(pd.Timestamp("2017-06-01"), 2450),
                arrowprops=dict(arrowstyle="->", color=RED), color=RED, fontsize=9)
    pk = y.idxmax()
    ax.annotate(f"Highest day\n{y.max():,.0f} GWh ({pk:%b %Y})", xy=(pk, y.max()), xytext=(pk - pd.Timedelta(days=1500), y.max() - 150),
                arrowprops=dict(arrowstyle="->", color=NAVY), fontsize=9)
    ax.set_ylabel("Energy met (GWh per day)")
    ax.set_title("India's daily electricity demand, 2015-2026")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, out, "01_demand_history.png")


def chart_temperature(s, slope, intercept, corr, out, region="Delhi"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, col, label, r in [(axes[0], f"{region.lower()}_tmax", "Daily maximum temperature (°C)", corr["max_temp"]),
                              (axes[1], "feels", "Feels-like temperature: daily mean + humidity (°C)", corr["feels_like"])]:
        ax.scatter(s[col], s["rel"] * 100, s=6, alpha=0.35, color=ORANGE if col == "feels" else GREY)
        ax.set_xlabel(label)
        ax.set_title(f"correlation r = {r:.2f}", fontsize=10, fontweight="normal")
        ax.axhline(100, color=GREY, lw=0.8, ls="--")
    xs = np.linspace(s["feels"].min(), s["feels"].max(), 50)
    axes[1].plot(xs, (intercept + slope / 100 * xs) * 100, color=RED, lw=2, label=f"+{slope:.1f}% demand per +1°C")
    axes[1].legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Demand vs that year's average (%)")
    fig.suptitle(f"{region}: humid heat, not peak temperature, drives electricity demand (Mar-Oct)", fontweight="bold")
    _save(fig, out, "02_temperature_vs_demand.png")


def chart_calendar(eff, out):
    d = eff.sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(d.index, d.values, color=[RED if v < 0 else GREEN for v in d.values])
    for i, v in enumerate(d.values):
        ax.text(v + 0.15 if v < 0 else v + 0.2, i, f"{v:+.1f}%", va="center", ha="left",
                fontsize=9, color="white" if v < -1 else NAVY, fontweight="bold")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Demand vs a typical day around it (%)")
    ax.set_title("Weekends and festivals cut national demand")
    _save(fig, out, "03_calendar_effects.png")


def chart_forecast(preds, out, start="2026-04-01", end="2026-07-15"):
    p = preds.loc[start:end]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(p.index, p["actual"], color=NAVY, lw=2, label="Actual")
    ax.plot(p.index, p["Gradient boosting"], color=ORANGE, lw=1.6, label="Forecast (7 days ahead)")
    ax.plot(p.index, p["Same day last week"], color=GREY, lw=1, ls="--", label="Naive: same day last week")
    ax.set_ylabel("GWh per day")
    ax.set_title("Week-ahead forecast vs actual, summer 2026 (unseen test data)")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, out, "04_forecast_vs_actual.png")


def chart_solar(yr, out):
    d = yr.loc[2017:, "solar_share_%"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(d.index.astype(str), d.values, color=ORANGE)
    for i, v in enumerate(d.values):
        ax.text(i, v + 0.2, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_ylabel("Solar as % of daily energy met")
    ax.set_title("Solar's share of India's electricity keeps rising")
    _save(fig, out, "05_solar_share.png")


def chart_regions(prof, out):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(prof.T.values, cmap="RdYlBu_r", aspect="auto", vmin=80, vmax=120)
    ax.set_xticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    names = {"NR": "North", "WR": "West", "SR": "South", "ER": "East", "NER": "North-East"}
    ax.set_yticks(range(len(prof.columns)), [names[c] for c in prof.columns])
    for i in range(prof.shape[1]):
        for j in range(12):
            ax.text(j, i, f"{prof.iloc[j, i]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_title("Each region peaks in a different month (monthly demand, 100 = region's average, 2022-25)")
    ax.spines[:].set_visible(False)
    _save(fig, out, "06_regional_seasonality.png")
