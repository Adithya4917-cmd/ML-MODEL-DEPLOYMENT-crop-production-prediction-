# ML part: load the saved model and turn raw inputs into predictions.
#
# Model = year TREND (a straight line per country+crop)  +  RANDOM FOREST on the rest.
# The forest sees state, crop, soil and weather. The year only enters through the trend,
# so 2024, 2030 and 2040 give different answers (see src/features.py for the full story).
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "crop_yield_model.joblib"
sys.path.insert(0, str(ROOT))

from src.features import (CAT, FEATURES, NUM, REF_YEAR, encode, reliability_label,  # noqa: E402
                          tree_logs, trend_for_rows, trend_value)


def _load_bundle():
    """Load the saved model. If it was saved by a different scikit-learn version (or is
    missing / broken), train a fresh one from data/crop_yield_dataset.csv (takes ~20 s)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = joblib.load(MODEL_FILE)
        if b["sklearn_version"].split(".")[:2] == sklearn.__version__.split(".")[:2]:
            return b
        print("scikit-learn version differs from the saved model -> retraining")
    except Exception as e:                                        # noqa: BLE001
        print(f"could not load saved model ({e!r}) -> retraining")
    from train_model import train_bundle
    b = train_bundle(verbose=False)
    try:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(b, MODEL_FILE, compress=("xz", 6))
    except OSError:
        pass
    return b


# load ONCE when the server starts
_b = _load_bundle()
model = _b["model"]                       # RandomForestRegressor (predicts the residual after the trend)
columns = _b["columns"]                   # the one-hot columns, in training order
TREND = _b["trend"]
WARMING = _b["warming"]
BASE_YEAR = _b["baseline_year"]
LAST_DATA_YEAR = _b["last_data_year"]
HISTORY = _b["history"]

SOIL_FIELDS = NUM + ["soil_type"]
BASE = {}                                  # (country, state, district, crop) -> typical weather + soil
for r in _b["baseline"].to_dict("records"):
    BASE[(r["country"], r["state"], r["district"], r["crop"])] = {f: r[f] for f in SOIL_FIELDS} | {"area_ha": r["area_ha"]}

# country > state > district > [crops]  (for the dropdowns)
META: dict = {}
for (c, s, d, k) in BASE:
    META.setdefault(c, {}).setdefault(s, {}).setdefault(d, []).append(k)
for c in META:
    for s in META[c]:
        for d in META[c][s]:
            META[c][s][d].sort()

KNOWN_COUNTRIES = sorted(META)
KNOWN_CROPS = sorted({k for (_, _, _, k) in BASE})

# the columns a user (form or CSV) MUST give
INPUT_COLS = ["country", "state", "district", "crop", "year", "area_harvested_ha"]
# optional: left empty -> recorded weather (years up to 2024) or projected weather (later years)
OPTIONAL_COLS = NUM
ALL_INPUT_COLS = INPUT_COLS + OPTIONAL_COLS


def valid_place(country, state, district, crop) -> str:
    """'' if the combination exists, else a short problem text."""
    if country not in META:
        return "unknown country"
    if state not in META[country]:
        return "unknown state/province"
    if district not in META[country][state]:
        return "unknown district"
    if crop not in META[country][state][district]:
        return "crop not grown in this district"
    return ""


def resolve(row: dict) -> dict:
    """Fill in weather + soil for one row.
    recorded  -> a real row exists in the dataset for that year
    projected -> recent average + warming trend * (year - baseline year)
    Anything the user typed in is kept (that value wins)."""
    key = (row["country"], row["state"], row["district"], row["crop"])
    year = int(row["year"])
    rec = HISTORY.get((*key, year))
    if rec is not None:
        vals = dict(zip(SOIL_FIELDS, rec))
        source = "recorded"
    else:
        vals = {f: BASE[key][f] for f in SOIL_FIELDS}
        delta = WARMING[row["country"]] * (year - BASE_YEAR)
        vals["annual_temp_c"] += delta
        vals["season_temp_c"] += delta
        source = "projected"
    typed = []
    for f in NUM:
        v = row.get(f)
        if v is not None and not pd.isna(v):
            vals[f] = float(v)
            typed.append(f)
    out = {**row, "year": year, **{f: float(vals[f]) for f in NUM}, "soil_type": vals["soil_type"],
           "weather_source": source + (" + your values" if typed else "")}
    return out


def fill_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """df has INPUT_COLS (+ optional weather/soil columns). Returns it with everything filled in."""
    return pd.DataFrame([resolve(r) for r in df.to_dict("records")])


def _matrix(df):
    return encode(df, columns).to_numpy(dtype=np.float32)


def predict_with_range(df: pd.DataFrame):
    """df = resolved rows (fill_inputs). Returns (prediction, low, high, reliability), yields in t/ha."""
    tr = trend_for_rows(TREND, df, year_col="year")
    tl = tree_logs(model, _matrix(df))                         # 100 trees x rows
    pred = np.exp(tr + tl.mean(axis=0))
    low = np.minimum(np.exp(tr + np.percentile(tl, 10, axis=0)), pred)
    high = np.maximum(np.exp(tr + np.percentile(tl, 90, axis=0)), pred)
    labels = [reliability_label(p, lo, hi) for p, lo, hi in zip(pred, low, high)]
    return pred, low, high, labels


# ---------------------------------------------------------------------------
# "Why this prediction?"
# Start = the average yield level in the reference year (2012).
# Each split of each tree moves the forest's answer up or down; we add the moves
# per group of inputs (crop, place, soil, temperature, humidity+rain).  The year
# trend is its own factor.  Moves are in log space, so factors MULTIPLY:
#     baseline x (1+crop) x (1+place) x ... x (1+year trend) = the prediction.
# ---------------------------------------------------------------------------
def _group(col: str) -> str:
    if col.startswith("crop_"):
        return "Crop"
    if col.startswith("country_") or col.startswith("state_"):
        return "Country & state"
    if col.startswith("soil_"):
        return "Soil"
    if col in ("annual_temp_c", "season_temp_c"):
        return "Temperature"
    return "Humidity & rainfall"


def explain_one(row: dict) -> dict:
    """row = one resolved row (with 'year')."""
    x = _matrix(pd.DataFrame([row]))
    start = 0.0
    moves = np.zeros(len(columns))
    for tree in model.estimators_:
        values = tree.tree_.value[:, 0, 0]                     # average residual in each node
        features = tree.tree_.feature                          # feature used to split each node
        path = tree.decision_path(x).indices                   # nodes this row passes through
        start += values[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            moves[features[parent]] += values[child] - values[parent]
    n = len(model.estimators_)
    start /= n
    moves /= n

    t_year = float(trend_value(TREND, row["country"], row["crop"], row["year"]))
    t_ref = float(trend_value(TREND, row["country"], row["crop"], REF_YEAR))
    groups: dict = {}
    for col, m in zip(columns, moves):
        groups[_group(col)] = groups.get(_group(col), 0.0) + m
    groups["Year (technology trend)"] = t_year - t_ref
    factors = [{"factor": g, "effect_pct": round(float(np.expm1(m)) * 100, 1)} for g, m in groups.items()]
    factors.sort(key=lambda f: abs(f["effect_pct"]), reverse=True)
    return {
        "baseline_yield_t_ha": round(float(np.exp(start + t_ref)), 3),
        "predicted_yield_t_ha": round(float(np.exp(start + t_ref + sum(groups.values()))), 3),
        "factors": factors,
    }


# ---------------------------------------------------------------------------
# Model information (shown on the page and at GET /model-info)
# metrics.json is written by train_model.py.
# ---------------------------------------------------------------------------
def model_info() -> dict:
    importances = sorted(zip(columns, model.feature_importances_), key=lambda t: -t[1])[:8]
    info = {
        "model": type(model).__name__,
        "trees": len(model.estimators_),
        "features": len(columns),
        "countries": KNOWN_COUNTRIES,
        "states": sum(len(v) for v in META.values()),
        "crops": len(KNOWN_CROPS),
        "target": "log(yield) minus a straight-line year trend per country + crop",
        "top_features": [{"feature": c, "importance": round(float(v), 3)} for c, v in importances],
        "metrics": None,
    }
    metrics_file = MODEL_DIR / "metrics.json"
    if metrics_file.exists():
        info["metrics"] = json.loads(metrics_file.read_text())
    return info
