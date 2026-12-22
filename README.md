# India Power Demand: drivers and week-ahead forecasting

How fast is India's electricity demand growing, what drives it day to day, and how well can we forecast it a week ahead? This project combines **12 years of official Grid-India daily data (2015 to December 2026)** with **daily weather for 9 major cities**, and builds a machine learning model that forecasts national demand 7 days ahead.

**Tools:** Python (Pandas, NumPy, scikit-learn, Matplotlib), pytest, Excel.

---

## Key findings

**1. Demand has grown 72% since 2015, and records keep breaking.** Average daily demand rose from 2,970 GWh (2015) to 5,114 GWh (2026, to 2 December). India met a record **270.8 GW peak on 21 May 2026** and its highest-energy day, **6,002 GWh, on 16 July 2026**. The April 2020 COVID lockdown cut demand by 24% versus April 2019.

![Demand history](outputs/01_demand_history.png)

**2. Humid heat, not peak temperature, drives demand.** In Delhi, a "feels-like" temperature (daily mean temperature combined with humidity) explains demand far better than the daily maximum (correlation 0.91 vs 0.54). Each +1°C of feels-like temperature adds about **3.7% to Delhi's demand**. Humid nights keep air conditioners running.

![Temperature vs demand](outputs/02_temperature_vs_demand.png)

**3. Weather explains swings in annual growth.** Growth fell to just 1.6% in 2025. April-June 2025 was cooler and wetter across the 9 cities (average maximum 35.6°C vs 37.0°C in 2024; 300 mm of rain vs 255 mm), and summer demand fell 1.5% year on year. In 2026, with a drier summer, demand jumped 9%.

**4. Festivals and weekends create predictable dips.** National demand falls 8.7% on Holi, 7.9% on Diwali, 5.0% on Independence Day and 3.3% on Sundays, compared with the days around them.

![Calendar effects](outputs/03_calendar_effects.png)

**5. Each region peaks in a different month.** The North peaks in June-July (about 23% above its average), the South in March, and the West in April. A single national summer plan hides very different regional pressures.

![Regional seasonality](outputs/06_regional_seasonality.png)

**6. Solar is a fast-growing share of supply.** Solar generation reported by Grid-India rose from 1.2% of daily energy met in 2017 to 11.5% in 2026.

![Solar share](outputs/05_solar_share.png)

---

## Week-ahead forecasting model

The model forecasts national daily demand **7 days ahead**, using only information that would be available a week earlier (demand up to day t-7, the calendar and the weather forecast for the target day).

- **Training data:** January 2016 to December 2024
- **Test data (never seen in training):** January 2025 to November 2026

| Model | Average error (MAPE), full test | Average error, Apr-Jun (summer) |
|---|---|---|
| **Gradient boosting** | **3.17%** | **3.22%** |
| Linear regression | 3.21% | 3.96% |
| Naive: same day last week | 3.92% | 5.28% |

The gradient boosting model cuts forecast error by **19% overall and 39% in summer** compared with the naive method, because it accounts for heat, humidity, festivals and weekdays. By permutation importance, its accuracy comes from weather (37%), calendar and festivals (33%) and recent demand (30%).

![Forecast vs actual](outputs/04_forecast_vs_actual.png)

### Design choices
- **Relative target:** the model predicts demand relative to the previous 4 weeks' level, so it keeps working as demand grows beyond anything seen in training (tree models cannot extrapolate raw levels).
- **No look-ahead:** all demand features are lagged by at least 7 days; a unit test checks this.
- **Feels-like temperature:** heat index computed from daily mean temperature and humidity (NOAA formula).

---

## Why this matters

- **Grid operators and power traders:** better week-ahead forecasts reduce costly last-minute power purchases, especially during heatwaves.
- **Utilities and planners:** humidity-driven demand and region-specific peaks should shape where capacity and storage are added.
- **Energy companies:** solar's growing share makes evening peaks (after sunset) the next big challenge.

## Limitations
- Weather is a simple average of 9 large cities, not population- or demand-weighted. Using actual weather assumes a perfect weather forecast; real forecasts would add some error.
- Festival dates are hard-coded for 2015-2026; regional festivals are not included.
- Grid-India's reported solar figures may not include all rooftop solar.
- A few days are missing where daily reports could not be read.

## Data sources
- **Demand:** Grid-India (formerly POSOCO) Daily Power Supply Position reports, compiled by Robbie Andrew (CICERO): [robbieandrew.github.io/india](https://robbieandrew.github.io/india)
- **Weather:** [Open-Meteo historical weather API](https://open-meteo.com/) (Delhi, Mumbai, Chennai, Kolkata, Jaipur, Lucknow, Ahmedabad, Hyderabad, Bengaluru)

The two input CSVs are too large for this repo. Download them from the links above into `data/` (see `data/README.md`).

## How to run

```bash
pip install -r requirements.txt
python run.py --power data/POSOCO_data.csv --weather data/open_meteo_9_cities.csv
pytest
```

## Project structure

```
india-power-demand/
├── run.py              # runs the full analysis and model
├── src/
│   ├── data.py         # loads and joins demand and weather
│   ├── features.py     # lags, heat index, calendar and festival features
│   ├── model.py        # models, time-based split, accuracy
│   └── insights.py     # insight tables and charts
├── tests/              # pytest unit tests
├── data/               # input CSVs
└── outputs/            # charts, Excel tables, summary.json
```

---
Suryanshi Arora · [LinkedIn](https://www.linkedin.com/in/suryanshi-arora-03b33b287) · [Portfolio](https://suryanshi265.github.io)
