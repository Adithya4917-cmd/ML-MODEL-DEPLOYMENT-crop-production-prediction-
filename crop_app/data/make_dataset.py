"""
make_dataset.py
---------------
Builds crop_app/data/crop_yield_dataset.csv  (India + China, every state/province,
districts, crops, years 2000-2024, weather + soil columns).

Columns
  country, state, district, crop, harvest_year, area_ha,
  annual_temp_c, season_temp_c, humidity_pct, annual_rainfall_mm,
  soil_type, soil_ph, soil_oc_pct, soil_n_kg_ha,
  yield_t_ha  (target),  production_t

IMPORTANT: the yields are SYNTHETIC. They are generated from agronomic rules
(crop temperature optimum, rainfall, humidity, soil quality, technology trend,
random weather noise) so that the ML model has real structure to learn.
If you obtain a real dataset with the same column names, drop it in
crop_app/data/crop_yield_dataset.csv and everything else (train_model.py, the API) works
unchanged.

Run (from crop_app):  python data/make_dataset.py
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from geography import COUNTRIES, CROPS, SOIL

START_YEAR, END_YEAR = 2000, 2024
BASE_YEAR = 2012             # climate/yield baselines are centred here
WARMING_PER_YEAR = 0.03      # deg C per year
TECH_GROWTH = {"India": 0.012, "China": 0.008}   # yearly yield growth (technology)

OUT = Path(__file__).parent / "crop_yield_dataset.csv"


def seeded(*parts) -> np.random.Generator:
    """Deterministic RNG for a name (same district always gets same offsets)."""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return np.random.default_rng(int(h[:12], 16))


def build() -> pd.DataFrame:
    master = np.random.default_rng(42)
    years = np.arange(START_YEAR, END_YEAR + 1)

    # shared yearly weather anomalies per country (e.g. a hot year, a drought year)
    anom = {}
    for c in COUNTRIES:
        anom[c] = {
            "t": master.normal(0, 0.4, len(years)),
            "r": master.normal(0, 0.15, len(years)),
            "h": master.normal(0, 2.0, len(years)),
        }

    rows = []
    for country, states in COUNTRIES.items():
        for state, s in states.items():
            for district in s["districts"]:
                rd = seeded(country, state, district)
                d_t = rd.normal(0, 0.8)                 # district temperature offset
                d_h = rd.normal(0, 3.0)
                d_r = np.exp(rd.normal(0, 0.12))
                ph0, oc0, n0 = SOIL[s["soil"]]
                d_ph = ph0 + rd.normal(0, 0.25)
                d_oc = max(0.15, oc0 * np.exp(rd.normal(0, 0.15)))
                d_n = max(60, n0 * np.exp(rd.normal(0, 0.10)))

                for crop in s["crops"]:
                    cp = CROPS[crop]
                    rc = seeded(country, state, district, crop)
                    region_mult = np.exp(rc.normal(0, 0.12))     # irrigation, management...
                    area_scale = np.exp(rc.normal(np.log(40000), 0.6))
                    base_y = cp["y_india"] if country == "India" else cp["y_china"]
                    season_factor = cp["season"] if country == "India" else cp["china_season"]

                    for i, yr in enumerate(years):
                        # ----- weather for this year -----
                        trend_t = WARMING_PER_YEAR * (yr - BASE_YEAR)
                        annual_t = s["t"] + d_t + trend_t + anom[country]["t"][i] + master.normal(0, 0.25)
                        season_t = (annual_t + s["amp"] * season_factor
                                    + 0.5 * anom[country]["t"][i] + master.normal(0, 0.6))
                        humidity = float(np.clip(s["h"] + d_h + anom[country]["h"][i] + master.normal(0, 2), 20, 95))
                        rain = s["r"] * d_r * np.exp(anom[country]["r"][i] + master.normal(0, 0.10))

                        # ----- yield = base * trend * temp * rain * humidity * soil * noise -----
                        tech = np.exp(TECH_GROWTH[country] * (yr - BASE_YEAR))
                        f_temp = max(0.6, np.exp(-0.5 * ((season_t - cp["opt_t"]) / cp["sd_t"]) ** 2))
                        f_rain = max(0.5, np.exp(-0.5 * (np.log(rain / cp["rain_opt"]) / 0.9) ** 2))
                        f_hum = 0.9 + 0.1 * np.exp(-0.5 * ((humidity - 70) / 20) ** 2)
                        f_ph = max(0.7, 1 - 0.05 * abs(d_ph - 6.8) ** 1.5)
                        f_oc = 0.9 + 0.1 * min(d_oc / 1.5, 1.3)
                        f_n = 0.85 + 0.15 * min(d_n / 220, 1.3)
                        noise = np.exp(master.normal(0, 0.06))
                        y = base_y * region_mult * tech * f_temp * f_rain * f_hum * f_ph * f_oc * f_n * noise

                        area = area_scale * np.exp(master.normal(0, 0.08)) * (1 + 0.004 * (yr - BASE_YEAR))
                        rows.append((
                            country, state, district, crop, int(yr), round(area, 0),
                            round(annual_t, 2), round(season_t, 2), round(humidity, 1), round(rain, 0),
                            s["soil"], round(d_ph + master.normal(0, 0.03), 2),
                            round(d_oc * np.exp(master.normal(0, 0.03)), 2),
                            round(d_n * np.exp(master.normal(0, 0.03)), 0),
                            round(y, 3),
                        ))

    cols = ["country", "state", "district", "crop", "harvest_year", "area_ha",
            "annual_temp_c", "season_temp_c", "humidity_pct", "annual_rainfall_mm",
            "soil_type", "soil_ph", "soil_oc_pct", "soil_n_kg_ha", "yield_t_ha"]
    df = pd.DataFrame(rows, columns=cols)

    # Calibrate: for every (country, crop) the average yield around 2012 equals the
    # reference yield in geography.CROPS, so numbers look realistic nationally while
    # state/district differences and weather effects are preserved.
    mid = df[df.harvest_year.between(2011, 2013)].groupby(["country", "crop"])["yield_t_ha"].mean()
    target = {(c, k): (p["y_india"] if c == "India" else p["y_china"])
              for c in COUNTRIES for k, p in CROPS.items()}
    scale = pd.Series({key: target[key] / mid[key] for key in mid.index})
    idx = pd.MultiIndex.from_frame(df[["country", "crop"]])
    df["yield_t_ha"] = (df["yield_t_ha"].values * scale.reindex(idx).values).round(3)

    df["production_t"] = (df["yield_t_ha"] * df["area_ha"]).round(1)
    return df


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df):,} rows -> {OUT}")
    print(df.groupby("country").agg(states=("state", "nunique"), districts=("district", "nunique"),
                                    crops=("crop", "nunique"), rows=("crop", "size")))
    print(df.sample(10, random_state=1).to_string(index=False))
