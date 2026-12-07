# Step 14: Testing.  Run from the crop_app folder:   python -m pytest -v
import os
import tempfile
from pathlib import Path

# use a fresh, empty test database (never touches the real one)
os.environ["CROP_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)
SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "sample_input.csv"

GOOD = {
    "country": "India", "crop": "Rice", "year": 2024, "area_harvested_ha": 47000000,
    "temp_change_annual_c": 1.0, "temp_change_djf_c": 1.0, "temp_change_mam_c": 1.0,
    "temp_change_jja_c": 0.8, "temp_change_son_c": 1.1,
}


def make_user(name, password="secret123"):
    r = client.post("/register", json={"username": name, "password": password})
    assert r.status_code == 201, r.text
    d = r.json()
    return {"Authorization": f"Bearer {d['token']}"}, d


ADMIN, ADMIN_INFO = make_user("admin_user")        # first user = admin
USER, USER_INFO = make_user("farmer1")             # second user = normal user
OTHER, _ = make_user("farmer2")


# ---------- application ----------
def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_webpage_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "Crop Yield Predictor" in r.text

def test_options_has_countries_and_crops():
    d = client.get("/options").json()
    assert len(d["countries"]) >= 1
    assert "Rice" in d["crops"]


# ---------- registration, login, roles ----------
def test_first_user_is_admin_rest_are_users():
    assert ADMIN_INFO["role"] == "admin"
    assert USER_INFO["role"] == "user"

def test_login_works_and_wrong_password_fails():
    assert client.post("/login", json={"username": "farmer1", "password": "secret123"}).status_code == 200
    assert client.post("/login", json={"username": "farmer1", "password": "wrong123"}).status_code == 401

def test_duplicate_username():
    r = client.post("/register", json={"username": "farmer1", "password": "abcdef"})
    assert r.status_code == 409

def test_short_password_rejected():
    assert client.post("/register", json={"username": "abc", "password": "1"}).status_code == 422

def test_password_is_hashed():
    from src import db
    stored = db.get_user_by_name("farmer1")["password_hash"]
    assert "secret123" not in stored

def test_must_be_logged_in():
    assert client.post("/predict", json=GOOD).status_code == 401
    assert client.get("/history").status_code == 401

def test_logout_ends_session():
    h, _ = make_user("temp_user")
    assert client.post("/logout", headers=h).status_code == 200
    assert client.get("/me", headers=h).status_code == 401

def test_only_admin_sees_users():
    assert client.get("/users", headers=USER).status_code == 403
    assert client.get("/users", headers=ADMIN).status_code == 200


# ---------- predictions ----------
def test_predict_works():
    r = client.post("/predict", json=GOOD, headers=USER)
    assert r.status_code == 200
    y = r.json()["predicted_yield_t_ha"]
    assert 0.5 < y < 15                       # rice yield is a few t/ha

def test_sugar_cane_higher_than_lentils():
    cane   = client.post("/predict", json={**GOOD, "crop": "Sugar cane", "area_harvested_ha": 5000000}, headers=USER).json()
    lentil = client.post("/predict", json={**GOOD, "crop": "Lentils, dry", "area_harvested_ha": 1500000}, headers=USER).json()
    assert cane["predicted_yield_t_ha"] > 5 * lentil["predicted_yield_t_ha"]

def test_every_country_works():
    for country in client.get("/options").json()["countries"]:
        r = client.post("/predict", json={**GOOD, "country": country}, headers=USER)
        assert r.status_code == 200, country


# ---------- bad inputs ----------
def test_unknown_crop():
    assert client.post("/predict", json={**GOOD, "crop": "Pizza"}, headers=USER).status_code == 400

def test_unknown_country():
    assert client.post("/predict", json={**GOOD, "country": "Mars"}, headers=USER).status_code == 400

def test_negative_area():
    assert client.post("/predict", json={**GOOD, "area_harvested_ha": -5}, headers=USER).status_code == 422

def test_missing_field():
    assert client.post("/predict", json={"country": "India"}, headers=USER).status_code == 422


# ---------- CSV upload + database ----------
def test_csv_upload_predicts_and_saves():
    before = len(client.get("/history?limit=10000", headers=USER).json())
    with open(SAMPLE, "rb") as f:
        r = client.post("/upload-csv", files={"file": ("sample_input.csv", f, "text/csv")}, headers=USER)
    d = r.json()
    assert r.status_code == 200
    assert d["predicted_rows"] == d["total_rows"] > 0
    after = len(client.get("/history?limit=10000", headers=USER).json())
    assert after == before + d["predicted_rows"]          # rows were saved to the database

def test_csv_bad_rows_are_skipped():
    csv = ("country,crop,year,area_harvested_ha,temp_change_annual_c,temp_change_djf_c,"
           "temp_change_mam_c,temp_change_jja_c,temp_change_son_c\n"
           "India,Rice,2024,47000000,1,1,1,0.8,1.1\n"
           "India,Pizza,2024,100,1,1,1,1,1\n")
    d = client.post("/upload-csv", files={"file": ("t.csv", csv.encode(), "text/csv")}, headers=USER).json()
    assert d["predicted_rows"] == 1
    assert d["errors"][0]["problem"] == "unknown crop"

def test_csv_wrong_file_type():
    r = client.post("/upload-csv", files={"file": ("t.txt", b"hi", "text/plain")}, headers=USER)
    assert r.status_code == 400

def test_csv_missing_columns():
    r = client.post("/upload-csv", files={"file": ("t.csv", b"a,b\n1,2", "text/csv")}, headers=USER)
    assert r.status_code == 400

def test_uploads_listed():
    assert len(client.get("/uploads", headers=USER).json()) >= 1


# ---------- UPDATE / DELETE + authorization ----------
def test_update_prediction():
    pid = client.post("/predict", json=GOOD, headers=USER).json()["id"]
    r = client.put(f"/predictions/{pid}", json={**GOOD, "crop": "Wheat"}, headers=USER)
    assert r.status_code == 200
    row = [h for h in client.get("/history?limit=10000", headers=USER).json() if h["id"] == pid][0]
    assert row["crop"] == "Wheat"

def test_delete_prediction():
    pid = client.post("/predict", json=GOOD, headers=USER).json()["id"]
    assert client.delete(f"/predictions/{pid}", headers=USER).status_code == 200
    ids = [h["id"] for h in client.get("/history?limit=10000", headers=USER).json()]
    assert pid not in ids
    assert client.delete(f"/predictions/{pid}", headers=USER).status_code == 404

def test_cannot_touch_someone_elses_prediction():
    pid = client.post("/predict", json=GOOD, headers=USER).json()["id"]
    assert client.delete(f"/predictions/{pid}", headers=OTHER).status_code == 403
    assert client.put(f"/predictions/{pid}", json=GOOD, headers=OTHER).status_code == 403
    assert client.delete(f"/predictions/{pid}", headers=ADMIN).status_code == 200   # admin can

def test_users_see_only_their_own_history():
    client.post("/predict", json=GOOD, headers=OTHER)
    mine = client.get("/history?limit=10000", headers=USER).json()
    assert all(h["username"] == "farmer1" for h in mine)
    everyone = client.get("/history?limit=10000", headers=ADMIN).json()
    assert {"farmer1", "farmer2"} <= {h["username"] for h in everyone}

def test_delete_upload_cascades_to_its_predictions():
    with open(SAMPLE, "rb") as f:
        d = client.post("/upload-csv", files={"file": ("sample_input.csv", f, "text/csv")}, headers=USER).json()
    uid = d["upload_id"]
    assert client.delete(f"/uploads/{uid}", headers=USER).status_code == 200
    left = [h for h in client.get("/history?limit=10000", headers=USER).json() if h["upload_id"] == uid]
    assert left == []                          # ON DELETE CASCADE removed them


# ---------- NEW: confidence range, explanation, model info ----------
def test_prediction_has_confidence_range():
    r = client.post("/predict", json=GOOD, headers=USER).json()
    assert r["yield_low_t_ha"] <= r["predicted_yield_t_ha"] <= r["yield_high_t_ha"]
    assert r["reliability"] in ("High", "Medium", "Low")

def test_explanation_adds_up_to_prediction():
    r = client.post("/predict", json=GOOD, headers=USER).json()
    ex = r["explanation"]
    assert {f["factor"] for f in ex["factors"]} == {"Crop", "Country", "Area harvested", "Year", "Temperature change"}
    # baseline x every factor's multiplier = the prediction (log effects multiply)
    total = 1 + ex["baseline_yield_t_ha"]
    for f in ex["factors"]:
        total *= 1 + f["effect_pct"] / 100
    assert abs((total - 1) - r["predicted_yield_t_ha"]) / r["predicted_yield_t_ha"] < 0.02

def test_model_info_is_public():
    m = client.get("/model-info").json()
    assert m["model"] == "RandomForestRegressor"
    assert m["trees"] == 100 and m["features"] == 134
    assert len(m["top_features"]) == 8

def test_csv_results_have_range():
    with open(SAMPLE, "rb") as f:
        d = client.post("/upload-csv", files={"file": ("sample_input.csv", f, "text/csv")}, headers=USER).json()
    for row in d["results"]:
        assert row["yield_low_t_ha"] <= row["predicted_yield_t_ha"] <= row["yield_high_t_ha"]
        assert row["reliability"] in ("High", "Medium", "Low")

def test_page_is_never_cached():
    assert client.get("/").headers["cache-control"] == "no-cache"
