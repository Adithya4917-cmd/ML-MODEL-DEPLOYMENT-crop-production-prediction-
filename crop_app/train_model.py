# Train the model.   Run from the crop_app folder:
#     python data/make_dataset.py      (only if you want to rebuild the CSV)
#     python train_model.py            (writes models/crop_yield_model.joblib + metrics.json)
#
# Model = YEAR TREND (straight line per country+crop)  +  RANDOM FOREST on the rest
# (weather, soil, state, crop).  See src/features.py for why.
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.features import (FEATURES, NUM, TARGET, REF_YEAR, encode, fit_trend,  # noqa: E402
                          reliability_label, trend_for_rows, tree_logs)

DATA = ROOT / "data" / "crop_yield_dataset.csv"
MODEL_DIR = ROOT / "models"
TEST_FROM = 2019            # time-based split: train 2000-2018, test 2019-2024


def new_forest():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                                 n_jobs=-1, random_state=0)


def fit_with_trend(train: pd.DataFrame, regressor):
    """returns (trend coefficients, one-hot columns, fitted regressor)"""
    coefs = fit_trend(train)
    resid = np.log(train[TARGET].values) - trend_for_rows(coefs, train)
    X = encode(train)
    reg = regressor.fit(X.to_numpy(dtype=np.float32), resid)
    return coefs, list(X.columns), reg


def predict_with_trend(coefs, cols, reg, df):
    X = encode(df, cols).to_numpy(dtype=np.float32)
    return np.exp(trend_for_rows(coefs, df) + reg.predict(X))


def scores(name, y, p):
    return {"model": name, "MAE": round(float(mean_absolute_error(y, p)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "R2": round(float(r2_score(y, p)), 3)}


def train_bundle(verbose=True):
    """Train on ALL data and return the bundle (also used as a fallback by src/ml.py)."""
    df = pd.read_csv(DATA)
    coefs, cols, rf = fit_with_trend(df, new_forest())

    last = df[df.harvest_year >= df.harvest_year.max() - 4]
    keys = ["country", "state", "district", "crop"]
    baseline = (last.groupby(keys)
                .agg(annual_temp_c=("annual_temp_c", "mean"), season_temp_c=("season_temp_c", "mean"),
                     humidity_pct=("humidity_pct", "mean"), annual_rainfall_mm=("annual_rainfall_mm", "mean"),
                     soil_type=("soil_type", "first"), soil_ph=("soil_ph", "mean"),
                     soil_oc_pct=("soil_oc_pct", "mean"), soil_n_kg_ha=("soil_n_kg_ha", "mean"),
                     area_ha=("area_ha", "mean")).reset_index())

    # warming slope (deg C per year) per country, measured from the data
    warming = {}
    for c, g in df.groupby("country"):
        yearly = g.groupby("harvest_year")["annual_temp_c"].mean()
        warming[c] = float(np.polyfit(yearly.index.values, yearly.values, 1)[0])

    # real recorded weather/soil for every (country, state, district, crop, year)
    history = {(r.country, r.state, r.district, r.crop, int(r.harvest_year)):
               (r.annual_temp_c, r.season_temp_c, r.humidity_pct, r.annual_rainfall_mm,
                r.soil_ph, r.soil_oc_pct, r.soil_n_kg_ha, r.soil_type)
               for r in df.itertuples()}
    if verbose:
        print(f"Final model trained on {len(df):,} rows ({df.harvest_year.min()}-{df.harvest_year.max()})")
    return {"model": rf, "columns": cols, "trend": coefs, "baseline": baseline,
            "baseline_year": float(last.harvest_year.mean()), "warming": warming,
            "history": history, "last_data_year": int(df.harvest_year.max()),
            "sklearn_version": sklearn.__version__}


def evaluate():
    """Honest test: train on the past (<=2018), predict the unseen future (2019-2024)."""
    df = pd.read_csv(DATA)
    train, test = df[df.harvest_year < TEST_FROM], df[df.harvest_year >= TEST_FROM]
    y = test[TARGET].values
    rows = []

    coefs, cols, rf = fit_with_trend(train, new_forest())
    p_rf = predict_with_trend(coefs, cols, rf, test)
    rows.append(scores("Random Forest + year trend (used)", y, p_rf))

    for name, reg in [("Gradient Boosting + year trend",
                       HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)),
                      ("Decision Tree + year trend",
                       DecisionTreeRegressor(min_samples_leaf=5, max_depth=18, random_state=0))]:
        c, cl, r = fit_with_trend(train, reg)
        rows.append(scores(name, y, predict_with_trend(c, cl, r, test)))

    # OLD approach: year is a normal input of the forest -> cannot extrapolate
    Xtr = encode(train.assign(year=train.harvest_year))
    old_cols = list(Xtr.columns) + ["year"]
    Xtr = np.column_stack([Xtr.to_numpy(dtype=np.float32), train.harvest_year.values])
    old = new_forest().fit(Xtr, np.log(train[TARGET].values))
    Xte = np.column_stack([encode(test, list(encode(train).columns)).to_numpy(dtype=np.float32),
                           test.harvest_year.values])
    rows.append(scores("Random Forest, year as plain input (old way)", y, np.exp(old.predict(Xte))))

    mean_yield = train.groupby(["country", "crop"])[TARGET].mean()
    base = np.array([mean_yield[(c, k)] for c, k in zip(test.country, test.crop)])
    rows.append(scores("Baseline (mean yield of country + crop)", y, base))

    # --- how good is the trees' 10%-90% range and the High/Medium/Low label? ---
    X = encode(test, cols).to_numpy(dtype=np.float32)
    tl = tree_logs(rf, X)
    tr = trend_for_rows(coefs, test)
    pred = np.exp(tr + tl.mean(axis=0))
    low = np.minimum(np.exp(tr + np.percentile(tl, 10, axis=0)), pred)
    high = np.maximum(np.exp(tr + np.percentile(tl, 90, axis=0)), pred)
    labels = np.array([reliability_label(p, lo, hi) for p, lo, hi in zip(pred, low, high)])
    ape = np.abs(pred - y) / y
    inside = float(np.mean((y >= low) & (y <= high)))
    by_label = {lab: f"{np.median(ape[labels == lab]) * 100:.0f}%" for lab in ("High", "Medium", "Low")
                if (labels == lab).any()}
    note = (f"Trained on 2000-{TEST_FROM - 1}, tested on the unseen years {TEST_FROM}-{df.harvest_year.max()}. "
            f"Median error by reliability label: {by_label}. The real yield fell inside the trees' range "
            f"{inside * 100:.0f}% of the time, so the range is the trees' spread, not a guarantee. "
            f"The data is synthetic (generated from agronomic rules), so treat the numbers as a demo.")
    metrics = {"train_years": f"2000-{TEST_FROM - 1}", "test_years": f"{TEST_FROM}-{df.harvest_year.max()}",
               "comparison": rows, "note": note}

    # --- the year check: same place, same weather, only the year changes ---
    one = test.iloc[[0]].copy()
    print("\nSame place + same weather, only the year changes:")
    for yr in (2024, 2030, 2040):
        r = one.copy(); r["harvest_year"] = yr
        old_x = np.column_stack([encode(r, list(encode(train).columns)).to_numpy(dtype=np.float32), [yr]])
        print(f"  {yr}: old way = {np.exp(old.predict(old_x))[0]:6.3f}   new (trend + forest) = "
              f"{predict_with_trend(coefs, cols, rf, r)[0]:6.3f}")
    return metrics


if __name__ == "__main__":
    metrics = evaluate()
    print("\nResults on unseen years:")
    for r in metrics["comparison"]:
        print(f"  {r['model']:<48} MAE={r['MAE']:<7} RMSE={r['RMSE']:<7} R2={r['R2']}")
    print("\n" + metrics["note"])
    bundle = train_bundle()
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_DIR / "crop_yield_model.joblib", compress=("xz", 6))
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    size = (MODEL_DIR / "crop_yield_model.joblib").stat().st_size / 1e6
    print(f"\nSaved models/crop_yield_model.joblib ({size:.1f} MB) and models/metrics.json")
