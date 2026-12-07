# ML part: load the saved model and turn raw inputs into predictions
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# load ONCE when the server starts
model   = joblib.load(MODEL_DIR / "crop_yield_model.joblib")
scaler  = joblib.load(MODEL_DIR / "scaler.joblib")
columns = joblib.load(MODEL_DIR / "model_columns.joblib")

NUM_COLS = ["year", "log_area", "temp_change_annual_c", "temp_change_djf_c",
            "temp_change_mam_c", "temp_change_jja_c", "temp_change_son_c"]

# the columns a user (form or CSV) must give
INPUT_COLS = ["country", "crop", "year", "area_harvested_ha",
              "temp_change_annual_c", "temp_change_djf_c", "temp_change_mam_c",
              "temp_change_jja_c", "temp_change_son_c"]

# crops / countries the model was trained on (read from the saved column names)
KNOWN_CROPS     = sorted(c[len("crop_"):] for c in columns if c.startswith("crop_"))
KNOWN_COUNTRIES = sorted(c[len("country_"):] for c in columns if c.startswith("country_"))


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw inputs -> the exact 134 model columns (same steps as the training notebook)."""
    X = df[INPUT_COLS].copy()

    # log of area: areas range from hundreds to tens of millions of hectares
    X["log_area"] = np.log1p(X["area_harvested_ha"])
    X = X.drop(columns=["area_harvested_ha"])

    # same one-hot encoding, same columns, same order as training
    X = pd.get_dummies(X, columns=["crop", "country"], dtype=int)
    X = X.reindex(columns=columns, fill_value=0)

    # same scaling as training
    X[NUM_COLS] = scaler.transform(X[NUM_COLS])
    return X


def predict_df(df: pd.DataFrame) -> np.ndarray:
    """df has INPUT_COLS (one or many rows). Returns yield in t/ha for every row."""
    # model predicts log(1 + yield) -> back to t/ha
    return np.expm1(model.predict(prepare_features(df)))


# ---------------------------------------------------------------------------
# NEW 1: confidence range
# A Random Forest is 100 separate trees. We ask every tree for its own answer.
# If the trees agree, the prediction is reliable; if they disagree, it is not.
# low  = the 10th percentile of the 100 tree answers (90% of trees say more)
# high = the 90th percentile of the 100 tree answers (90% of trees say less)
# Checked in the notebook (Step 11) on unseen years 2015-2024: the label works
# (median error High 7%, Medium 16%, Low 29%), but the real yield fell inside the
# range only ~47% of the time, so it is the trees' range, NOT an 80% guarantee.
# ---------------------------------------------------------------------------
def reliability_label(pred, low, high):
    """How wide is the range compared with the prediction itself?"""
    width = (high - low) / max(pred, 1e-9)
    if width <= 0.25:
        return "High"        # trees agree within about +/-12%
    if width <= 0.60:
        return "Medium"
    return "Low"             # trees disagree a lot: treat this number with care


def predict_with_range(df: pd.DataFrame):
    """Returns (prediction, low, high, reliability) arrays, all yields in t/ha."""
    X = prepare_features(df).to_numpy(dtype=np.float32)
    tree_logs = np.stack([tree.predict(X) for tree in model.estimators_])   # 100 x rows
    pred = np.expm1(tree_logs.mean(axis=0))                  # same as model.predict
    tree_yields = np.expm1(tree_logs)
    low = np.minimum(np.percentile(tree_yields, 10, axis=0), pred)
    high = np.maximum(np.percentile(tree_yields, 90, axis=0), pred)
    labels = [reliability_label(p, lo, hi) for p, lo, hi in zip(pred, low, high)]
    return pred, low, high, labels


# ---------------------------------------------------------------------------
# NEW 2: "Why this prediction?"
# Every tree starts at the average training yield (its root) and each split on
# the way down moves the answer up or down. We add up how much each feature moved
# it, over all 100 trees. Start + all moves = the model's prediction (exactly).
# Moves are in log space, so each one MULTIPLIES the yield: effect = e^move - 1.
# ---------------------------------------------------------------------------
GROUPS = [("Crop", "crop_"), ("Country", "country_"), ("Area harvested", "log_area"),
          ("Year", "year"), ("Temperature change", "temp_change_")]


def explain_one(row: dict) -> dict:
    x = prepare_features(pd.DataFrame([row])).to_numpy(dtype=np.float32)
    start = 0.0
    moves = np.zeros(len(columns))
    for tree in model.estimators_:
        values = tree.tree_.value[:, 0, 0]               # average log-yield in each node
        features = tree.tree_.feature                     # feature used to split each node
        path = tree.decision_path(x).indices              # nodes this row passes through
        start += values[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            moves[features[parent]] += values[child] - values[parent]
    n = len(model.estimators_)
    start /= n
    moves /= n

    factors = []
    for name, prefix in GROUPS:
        move = sum(m for col, m in zip(columns, moves) if col.startswith(prefix))
        factors.append({"factor": name, "effect_pct": round(float(np.expm1(move)) * 100, 1)})
    factors.sort(key=lambda f: abs(f["effect_pct"]), reverse=True)
    return {
        "baseline_yield_t_ha": round(float(np.expm1(start)), 3),
        "predicted_yield_t_ha": round(float(np.expm1(start + moves.sum())), 3),
        "factors": factors,
    }


# ---------------------------------------------------------------------------
# Model information (shown on the page and at GET /model-info)
# metrics.json is written by the training notebook, if it has been run.
# ---------------------------------------------------------------------------
def model_info() -> dict:
    importances = sorted(zip(columns, model.feature_importances_), key=lambda t: -t[1])[:8]
    info = {
        "model": type(model).__name__,
        "trees": len(model.estimators_),
        "features": len(columns),
        "countries": KNOWN_COUNTRIES,
        "crops": len(KNOWN_CROPS),
        "target": "log(1 + yield in t/ha)",
        "top_features": [{"feature": c, "importance": round(float(v), 3)} for c, v in importances],
        "metrics": None,
    }
    metrics_file = MODEL_DIR / "metrics.json"
    if metrics_file.exists():
        info["metrics"] = json.loads(metrics_file.read_text())
    return info
