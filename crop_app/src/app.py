# FastAPI app: the API + serves the single webpage
# Run from the crop_app folder:   python -m uvicorn src.app:app --reload
from pathlib import Path
import io
import sqlite3

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from src import db
from src.ml import (predict_with_range, explain_one, model_info,
                    INPUT_COLS, KNOWN_CROPS, KNOWN_COUNTRIES)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Crop Yield Predictor")
db.init_db()                      # creates the database + tables if they don't exist


# ---------- inputs ----------
class CropInput(BaseModel):
    country: str
    crop: str
    year: int = Field(ge=1961, le=2050)
    area_harvested_ha: float = Field(gt=0)
    temp_change_annual_c: float
    temp_change_djf_c: float
    temp_change_mam_c: float
    temp_change_jja_c: float
    temp_change_son_c: float


class Account(BaseModel):
    username: str = Field(min_length=3, max_length=30, pattern=r"^[A-Za-z0-9_]+$")
    password: str = Field(min_length=6, max_length=100)


# ---------- authentication: who is calling? ----------
bearer = HTTPBearer(auto_error=False)       # reads "Authorization: Bearer <token>"


def current_user(cred: HTTPAuthorizationCredentials = Depends(bearer)):
    if cred is None:
        raise HTTPException(401, "Please log in")
    user = db.get_user_by_token(cred.credentials)
    if user is None:
        raise HTTPException(401, "Session expired, please log in again")
    return user


def admin_only(user=Depends(current_user)):
    if user["role"] != "admin":
        raise HTTPException(403, "Admins only")
    return user


def owner_filter(user):
    """admin sees everything (None), a normal user only their own rows"""
    return None if user["role"] == "admin" else user["id"]


def check_owner(row, user, what):
    """authorization: you can only change your own rows, unless you are admin"""
    if row is None:
        raise HTTPException(404, f"{what} not found")
    if user["role"] != "admin" and row["user_id"] != user["id"]:
        raise HTTPException(403, f"You can only change your own {what.lower()}s")


def run_model(data: CropInput):
    """check crop/country, predict, return one row with the answer added"""
    if data.country not in KNOWN_COUNTRIES:
        raise HTTPException(400, f"Unknown country: {data.country}")
    if data.crop not in KNOWN_CROPS:
        raise HTTPException(400, f"Unknown crop: {data.crop}")
    row = data.model_dump()
    pred, low, high, label = predict_with_range(pd.DataFrame([row]))
    pred = float(pred[0])
    row["predicted_yield_t_ha"] = round(pred, 3)
    row["estimated_production_t"] = round(pred * data.area_harvested_ha, 1)
    # NEW: confidence range from the 100 trees + a reliability label
    row["yield_low_t_ha"] = round(float(low[0]), 3)
    row["yield_high_t_ha"] = round(float(high[0]), 3)
    row["reliability"] = label[0]
    # NEW: which inputs pushed the yield up or down
    row["explanation"] = explain_one(data.model_dump())
    return row


# ---------- the webpage + public info ----------
@app.get("/")
def home():
    # no-cache: the browser must check for a new version every time,
    # so an old saved copy of the page is never shown after an update
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    return {"countries": KNOWN_COUNTRIES, "crops": KNOWN_CROPS}


@app.get("/model-info")
def get_model_info():
    """model name, size, most important features and (if trained) test metrics"""
    return model_info()


# ---------- register / login / logout ----------
@app.post("/register", status_code=201)
def register(acc: Account):
    try:
        user = db.add_user(acc.username, acc.password)
    except sqlite3.IntegrityError:                     # UNIQUE username broken
        raise HTTPException(409, "Username already taken")
    return {**user, "token": db.create_session(user["id"])}


@app.post("/login")
def login(acc: Account):
    user = db.get_user_by_name(acc.username)
    if user is None or not db.check_password(acc.password, user["password_hash"]):
        raise HTTPException(401, "Wrong username or password")
    return {"id": user["id"], "username": user["username"], "role": user["role"],
            "token": db.create_session(user["id"])}


@app.post("/logout")
def logout(cred: HTTPAuthorizationCredentials = Depends(bearer), user=Depends(current_user)):
    db.delete_session(cred.credentials)
    return {"message": "Logged out"}


@app.get("/me")
def me(user=Depends(current_user)):
    return user


# ---------- CREATE: single prediction (from the form) ----------
@app.post("/predict")
def predict(data: CropInput, user=Depends(current_user)):
    row = run_model(data)
    row["id"] = db.add_predictions([row], user["id"], source="form")    # save to database
    return row


# ---------- CREATE: CSV upload, predict every row + save ----------
@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...), user=Depends(current_user)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a .csv file")

    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read the CSV file")

    missing = [c for c in INPUT_COLS if c not in df.columns]
    if missing:
        raise HTTPException(400, f"CSV is missing columns: {missing}")

    df = df[INPUT_COLS].copy()

    # check every row; bad rows are reported, not predicted
    num = INPUT_COLS[2:]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    problem = pd.Series("", index=df.index)
    problem[~df["country"].isin(KNOWN_COUNTRIES)] = "unknown country"
    problem[~df["crop"].isin(KNOWN_CROPS)] = "unknown crop"
    problem[df[num].isna().any(axis=1)] = "missing or non-numeric value"
    problem[df["area_harvested_ha"] <= 0] = "area must be > 0"

    good = df[problem == ""].copy()
    if len(good) > 0:
        pred, low, high, label = predict_with_range(good)
        good["predicted_yield_t_ha"] = pred.round(3)
        good["estimated_production_t"] = (good["predicted_yield_t_ha"] * good["area_harvested_ha"]).round(1)
        good["yield_low_t_ha"] = low.round(3)
        good["yield_high_t_ha"] = high.round(3)
        good["reliability"] = label

    upload_id = db.add_upload(user["id"], file.filename, len(df), len(good))
    db.add_predictions(good.to_dict("records"), user["id"], source="csv", upload_id=upload_id)

    errors = [{"row": int(i) + 2, "problem": p} for i, p in problem[problem != ""].items()]  # +2 = CSV line number
    return {
        "upload_id": upload_id,
        "filename": file.filename,
        "total_rows": len(df),
        "predicted_rows": len(good),
        "errors": errors,
        "results": good.to_dict("records"),
    }


# ---------- READ ----------
@app.get("/history")
def history(limit: int = 50, user=Depends(current_user)):
    return db.get_history(owner_filter(user), limit)


@app.get("/uploads")
def uploads(user=Depends(current_user)):
    return db.get_uploads(owner_filter(user))


@app.get("/users")
def users(admin=Depends(admin_only)):
    return db.get_users()


# ---------- UPDATE: change the inputs of a saved prediction, predict again ----------
@app.put("/predictions/{pred_id}")
def update_prediction(pred_id: int, data: CropInput, user=Depends(current_user)):
    check_owner(db.get_prediction(pred_id), user, "Prediction")
    row = run_model(data)
    db.update_prediction(pred_id, row)
    return {**row, "id": pred_id}


# ---------- DELETE ----------
@app.delete("/predictions/{pred_id}")
def delete_prediction(pred_id: int, user=Depends(current_user)):
    check_owner(db.get_prediction(pred_id), user, "Prediction")
    db.delete_prediction(pred_id)
    return {"message": f"Prediction {pred_id} deleted"}


@app.delete("/uploads/{upload_id}")
def delete_upload(upload_id: int, user=Depends(current_user)):
    check_owner(db.get_upload(upload_id), user, "Upload")
    db.delete_upload(upload_id)                 # its predictions go too (ON DELETE CASCADE)
    return {"message": f"Upload {upload_id} and its predictions deleted"}
