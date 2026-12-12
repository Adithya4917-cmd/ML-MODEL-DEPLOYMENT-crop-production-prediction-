# Crop Yield Predictor (FastAPI) - India & China, all states / provinces

Predicts crop yield (t/ha) for a **country > state/province > district > crop > harvest year (2000-2050)**.
Weather (annual temp, 3-month season temp, humidity, rainfall) and soil (type, pH, organic carbon, nitrogen)
are filled in automatically, or you can type your own values.

## Structure
```
crop_app/
├── src/
│   ├── app.py        FastAPI app (endpoints + serves the webpage)
│   ├── ml.py         loads the model, fills in weather/soil, predicts, explains
│   ├── features.py   shared helpers: encoding + the year-trend maths (used by training AND serving)
│   └── db.py         SQLite database (users, predictions, uploads)
├── data/
│   ├── geography.py          28 Indian states + 31 Chinese provinces, districts, crops, climate, soil
│   ├── make_dataset.py       builds crop_yield_dataset.csv (synthetic, 2000-2024)
│   └── crop_yield_dataset.csv
├── train_model.py    trains the model, writes models/ (run this to RE-TRAIN)
├── models/           crop_yield_model.joblib, metrics.json
├── static/index.html single webpage
├── sample_data/sample_input.csv
├── tests/test_app.py
└── requirements.txt
```

## How the model works (and why 2024 and 2030 now differ)
A Random Forest cannot extrapolate in time: if `year` is an input, every year after 2024 lands in the
same leaves as 2024 and the answer never changes. So:

1. **Trend:** `log(yield) = a + b*year` for every (country, crop). A straight line keeps going past 2024.
2. **Random Forest:** learns what the trend cannot explain, from state, crop, soil and weather. `year` is not an input.
3. `yield = exp( trend(year) + forest_answer )`. For years after 2024 the weather is projected with the
   warming trend, so the forest part changes too.

## Re-train
```powershell
python data/make_dataset.py     # optional: rebuild the CSV (or put your real CSV there, same column names)
python train_model.py           # prints the test results and saves models/
```
The saved model is checked on start-up: if it was saved by a different scikit-learn version, the app retrains
itself automatically (about 20 seconds).

The dataset is **synthetic** (generated from agronomic rules). Replace `data/crop_yield_dataset.csv` with real
data (same columns) and re-run `train_model.py` to use it.

## Endpoints
| Method | URL | Does |
|---|---|---|
| GET | `/` | webpage |
| GET | `/health` | status check |
| GET | `/options` | countries, crops and country > state > district > crops (for the dropdowns) |
| GET | `/model-info` | model card + test metrics |
| POST | `/register`, `/login`, `/logout`, GET `/me` | accounts (first user = admin) |
| POST | `/predict` | one prediction, saved to DB |
| PUT / DELETE | `/predictions/{id}` | update / delete a saved prediction |
| POST | `/upload-csv` | predict every CSV row, saved to DB |
| GET / DELETE | `/history`, `/uploads`, `/uploads/{id}` | saved predictions and uploads |
| GET | `/users` | admin only |
| GET | `/docs` | API test page |

## Run (local)
```powershell
pip install -r requirements.txt
python -m uvicorn src.app:app --reload
```
Local URL: http://127.0.0.1:8000

## Test
```powershell
python -m pytest -v
```

## LAN URL (same Wi-Fi)
```powershell
python -m uvicorn src.app:app --host 0.0.0.0 --port 8000
ipconfig        # find IPv4, e.g. 192.168.1.25
```
LAN URL: http://192.168.1.25:8000

## Public URL
Option 1, Cloudflare tunnel (no account):
```powershell
cloudflared tunnel --url http://localhost:8000
```
Option 2, ngrok:
```powershell
ngrok http 8000
```

Option 3, Render (permanent): push to GitHub → render.com → New Web Service →
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn src.app:app --host 0.0.0.0 --port $PORT`

(Render's free disk resets on restart, so the SQLite history is cleared then.)
