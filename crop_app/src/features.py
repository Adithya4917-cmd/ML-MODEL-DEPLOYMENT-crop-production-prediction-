# Shared helpers for training (train_model.py) AND serving (src/ml.py).
# Nothing in this file loads a model, so it is safe to import from both.
import numpy as np
import pandas as pd

# categorical inputs (one-hot encoded) and numeric inputs
CAT = ["country", "state", "crop", "soil_type"]
NUM = ["annual_temp_c", "season_temp_c", "humidity_pct", "annual_rainfall_mm",
       "soil_ph", "soil_oc_pct", "soil_n_kg_ha"]
FEATURES = CAT + NUM          # NOTE: year and area are NOT features of the forest (see below)
TARGET = "yield_t_ha"
REF_YEAR = 2012               # the "average" year the explanation starts from

# ---------------------------------------------------------------------------
# WHY THE OLD MODEL GAVE THE SAME ANSWER FOR 2024, 2030, 2040 ...
#   A Random Forest cannot extrapolate: every year after the last training year
#   (2024) ends up in the same leaf as 2024, so its answer never changes.
#
# THE FIX = two parts
#   1) TREND:   log(yield) = a + b * year   (one straight line per country + crop).
#               A straight line keeps going: 2030, 2040 ... give new values.
#   2) FOREST:  predicts only what the trend cannot explain (the "residual") from
#               weather + soil + place.  The year is NOT given to the forest.
#   final yield = exp( trend(year) + forest_residual )
# ---------------------------------------------------------------------------


def fit_trend(df: pd.DataFrame) -> dict:
    """a, b of log(yield) = a + b*(year-2000) for every (country, crop)."""
    coefs = {}
    for (country, crop), g in df.groupby(["country", "crop"]):
        b, a = np.polyfit(g["harvest_year"] - 2000, np.log(g[TARGET]), 1)
        coefs[(country, crop)] = (float(a), float(b))
    return coefs


def trend_value(coefs: dict, country, crop, year):
    a, b = coefs[(country, crop)]
    return a + b * (np.asarray(year, dtype=float) - 2000)


def trend_for_rows(coefs: dict, df: pd.DataFrame, year_col="harvest_year") -> np.ndarray:
    return np.array([trend_value(coefs, c, k, y) for c, k, y in
                     zip(df["country"], df["crop"], df[year_col])], dtype=float)


def encode(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Raw inputs -> one-hot columns + numeric columns (same order every time)."""
    X = pd.get_dummies(df[FEATURES], columns=CAT, dtype=int)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


def tree_logs(rf, X: np.ndarray) -> np.ndarray:
    """Residual answer of EVERY tree: array (n_trees, n_rows)."""
    return np.stack([tree.predict(X) for tree in rf.estimators_])


def reliability_label(pred, low, high):
    """How wide is the trees' range compared with the prediction itself?"""
    width = (high - low) / max(pred, 1e-9)
    if width <= 0.25:
        return "High"
    if width <= 0.60:
        return "Medium"
    return "Low"
