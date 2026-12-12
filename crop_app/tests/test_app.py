# Testing.  Run from the crop_app folder:   python -m pytest -v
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
    "country": "India", "state": "Punjab", "district": "Ludhiana", "crop": "Wheat",
    "year": 2030, "area_harvested_ha": 105000,
}


def make_user(name, password="secret123"):
    r = client.post("/register", json={"username": name, "password": password})
    assert r.status_code == 201, r.text
    d = r.json()
    return {"Authorization": f"Bearer {d['token']}"}, d


ADMIN, ADMIN_INFO = make_user("admin_user")        # first user = admin
USER, USER_INFO = make_user("farmer1")             # second user = normal user
OTHER, _ = make_user("farmer2")


def predict(**changes):
    return client.post("/predict", json={**GOOD, **changes}, headers=USER)


# ---------- application ----------
def test_health():
    assert client.get("/health").json() == {"status": "ok"}

def test_webpage_loads():
    r = client.get("/")
    assert r.status_code == 200
    assert "Crop Yield Predictor" in r.text

def test_options_cover_every_state_and_province():
    d = client.get("/options").json()
    assert d["countries"] == ["China", "India"]
    assert len(d["places"]["India"]) == 28 and len(d["places"]["China"]) == 31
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
    r = predict()
    assert r.status_code == 200
    d = r.json()
    assert 2 < d["predicted_yield_t_ha"] < 12            # wheat yield is a few t/ha
    assert d["estimated_production_t"] > 0

def test_sugarcane_higher_than_rapeseed():
    place = {"state": "Uttar Pradesh", "district": "Meerut"}
    cane = predict(**place, crop="Sugarcane").json()
    seed = predict(**place, crop="Rapeseed").json()
    assert cane["predicted_yield_t_ha"] > 5 * seed["predicted_yield_t_ha"]

def test_every_state_and_province_works():
    places = client.get("/options").json()["places"]
    for country, states in places.items():
        for state, districts in states.items():
            district = next(iter(districts))
            crop = districts[district][0]
            r = client.post("/predict", json={"country": country, "state": state, "district": district,
                                              "crop": crop, "year": 2030, "area_harvested_ha": 1000}, headers=USER)
            assert r.status_code == 200, (country, state, district, crop, r.text)


# ---------- THE YEAR FIX: 2024 / 2030 / 2040 must not be the same ----------
def test_different_years_give_different_yields():
    ys = [predict(year=y).json()["predicted_yield_t_ha"] for y in (2024, 2030, 2040)]
    assert len(set(ys)) == 3, ys
    assert ys[0] < ys[1] < ys[2]                          # technology trend raises yield

def test_same_weather_still_changes_with_year():
    w = {"annual_temp_c": 24, "season_temp_c": 17, "humidity_pct": 62, "annual_rainfall_mm": 650,
         "soil_ph": 7.8, "soil_oc_pct": 0.55, "soil_n_kg_ha": 230}
    a = predict(year=2024, **w).json()["predicted_yield_t_ha"]
    b = predict(year=2030, **w).json()["predicted_yield_t_ha"]
    assert b > a

def test_recorded_vs_projected_weather():
    assert predict(year=2024).json()["weather_source"] == "recorded"
    assert predict(year=2030).json()["weather_source"] == "projected"
    assert "your values" in predict(year=2030, humidity_pct=70).json()["weather_source"]

def test_hotter_weather_changes_prediction():
    cool = predict(season_temp_c=14).json()["predicted_yield_t_ha"]
    hot = predict(season_temp_c=30).json()["predicted_yield_t_ha"]
    assert cool != hot


# ---------- bad inputs ----------
def test_unknown_crop():
    assert predict(crop="Pizza").status_code == 400

def test_unknown_country():
    assert predict(country="Mars").status_code == 400

def test_unknown_state_and_district():
    assert predict(state="Atlantis").status_code == 400
    assert predict(district="Nowhere").status_code == 400

def test_crop_not_grown_in_this_state():
    assert predict(crop="Sugarcane").status_code == 400    # Punjab does not grow sugarcane in the data

def test_negative_area():
    assert predict(area_harvested_ha=-5).status_code == 422

def test_year_out_of_range():
    assert predict(year=1990).status_code == 422
    assert predict(year=2100).status_code == 422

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

def test_csv_without_optional_columns():
    csv = ("country,state,district,crop,year,area_harvested_ha\n"
           "India,Punjab,Ludhiana,Wheat,2030,105000\n"
           "China,Henan,Zhoukou,Wheat,2035,190000\n")
    d = client.post("/upload-csv", files={"file": ("t.csv", csv.encode(), "text/csv")}, headers=USER).json()
    assert d["predicted_rows"] == 2 and d["errors"] == []

def test_csv_bad_rows_are_skipped():
    csv = ("country,state,district,crop,year,area_harvested_ha\n"
           "India,Punjab,Ludhiana,Wheat,2030,105000\n"
           "India,Punjab,Ludhiana,Pizza,2030,100\n"
           "India,Atlantis,Ludhiana,Wheat,2030,100\n"
           "India,Punjab,Ludhiana,Wheat,1950,100\n")
    d = client.post("/upload-csv", files={"file": ("t.csv", csv.encode(), "text/csv")}, headers=USER).json()
    assert d["predicted_rows"] == 1
    assert [e["problem"] for e in d["errors"]] == ["crop not grown in this district",
                                                   "unknown state/province", "year must be 2000-2050"]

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
    pid = predict().json()["id"]
    r = client.put(f"/predictions/{pid}", json={**GOOD, "crop": "Rice"}, headers=USER)
    assert r.status_code == 200
    row = [h for h in client.get("/history?limit=10000", headers=USER).json() if h["id"] == pid][0]
    assert row["crop"] == "Rice"

def test_delete_prediction():
    pid = predict().json()["id"]
    assert client.delete(f"/predictions/{pid}", headers=USER).status_code == 200
    ids = [h["id"] for h in client.get("/history?limit=10000", headers=USER).json()]
    assert pid not in ids
    assert client.delete(f"/predictions/{pid}", headers=USER).status_code == 404

def test_cannot_touch_someone_elses_prediction():
    pid = predict().json()["id"]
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


# ---------- confidence range, explanation, model info ----------
def test_prediction_has_confidence_range():
    r = predict().json()
    assert r["yield_low_t_ha"] <= r["predicted_yield_t_ha"] <= r["yield_high_t_ha"]
    assert r["reliability"] in ("High", "Medium", "Low")

def test_explanation_adds_up_to_prediction():
    r = predict(year=2035).json()
    ex = r["explanation"]
    names = {f["factor"] for f in ex["factors"]}
    assert names == {"Crop", "Country & state", "Soil", "Temperature", "Humidity & rainfall", "Year (technology trend)"}
    total = ex["baseline_yield_t_ha"]                  # baseline x every factor's multiplier = prediction
    for f in ex["factors"]:
        total *= 1 + f["effect_pct"] / 100
    assert abs(total - r["predicted_yield_t_ha"]) / r["predicted_yield_t_ha"] < 0.02

def test_model_info_is_public():
    m = client.get("/model-info").json()
    assert m["model"] == "RandomForestRegressor"
    assert m["trees"] == 100 and m["states"] == 59
    assert len(m["top_features"]) == 8

def test_csv_results_have_range():
    with open(SAMPLE, "rb") as f:
        d = client.post("/upload-csv", files={"file": ("sample_input.csv", f, "text/csv")}, headers=USER).json()
    for row in d["results"]:
        assert row["yield_low_t_ha"] <= row["predicted_yield_t_ha"] <= row["yield_high_t_ha"]
        assert row["reliability"] in ("High", "Medium", "Low")

def test_page_is_never_cached():
    assert client.get("/").headers["cache-control"] == "no-cache"
