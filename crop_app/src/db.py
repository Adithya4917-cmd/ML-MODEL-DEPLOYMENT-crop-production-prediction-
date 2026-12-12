# Database part: SQLite (a single file, built into Python - nothing to install)
import os
import sqlite3
import hashlib
from contextlib import contextmanager
import secrets
from pathlib import Path
from datetime import datetime

# new file name because the tables changed (users + foreign keys)
DB_PATH = Path(os.environ.get("CROP_DB", Path(__file__).resolve().parent.parent / "crop_yield.db"))


@contextmanager
def connect():
    """open the DB, save (commit) at the end, undo (rollback) on error, always close"""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row              # rows behave like dicts
    con.execute("PRAGMA foreign_keys = ON")    # SQLite checks foreign keys only when this is on
    try:
        with con:                              # commit or rollback
            yield con
    finally:
        con.close()


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db():
    """create the tables the first time the app starts"""
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,                 -- never the real password
                role          TEXT NOT NULL CHECK (role IN ('user', 'admin')),
                created_at    TEXT NOT NULL
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token      TEXT PRIMARY KEY,                 -- random login token
                user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL
            )""")
        con.execute("""
            CREATE TABLE IF NOT EXISTS uploads (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                filename    TEXT NOT NULL,
                total_rows  INTEGER NOT NULL,
                ok_rows     INTEGER NOT NULL,
                created_at  TEXT NOT NULL
            )""")
        # the table layout changed (state, district, weather, soil): an OLD predictions table
        # (from the country+temperature-change version) is dropped and re-created. Users are kept.
        cols = [r[1] for r in con.execute("PRAGMA table_info(predictions)").fetchall()]
        if cols and "district" not in cols:
            con.execute("DROP TABLE predictions")
            con.execute("DELETE FROM uploads")
        con.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id                     INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id                INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                upload_id              INTEGER REFERENCES uploads(id) ON DELETE CASCADE,  -- NULL for form
                source                 TEXT NOT NULL CHECK (source IN ('form', 'csv')),
                country                TEXT NOT NULL,
                state                  TEXT NOT NULL,
                district               TEXT NOT NULL,
                crop                   TEXT NOT NULL,
                year                   INTEGER NOT NULL,
                area_harvested_ha      REAL NOT NULL,
                annual_temp_c          REAL NOT NULL,
                season_temp_c          REAL NOT NULL,
                humidity_pct           REAL NOT NULL,
                annual_rainfall_mm     REAL NOT NULL,
                soil_type              TEXT NOT NULL,
                soil_ph                REAL NOT NULL,
                soil_oc_pct            REAL NOT NULL,
                soil_n_kg_ha           REAL NOT NULL,
                predicted_yield_t_ha   REAL NOT NULL,
                estimated_production_t REAL NOT NULL,
                created_at             TEXT NOT NULL
            )""")


# ================= users + login =================
def hash_password(password, salt=None):
    """PBKDF2: a slow, salted hash, so stolen hashes are hard to crack"""
    salt = salt or secrets.token_hex(16)
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()
    return f"{salt}${h}"


def check_password(password, stored):
    salt = stored.split("$")[0]
    return secrets.compare_digest(hash_password(password, salt), stored)


def add_user(username, password):
    """first user to register becomes admin, everyone after is a normal user"""
    with connect() as con:
        first = con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        role = "admin" if first else "user"
        cur = con.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (username, hash_password(password), role, now()))
        return {"id": cur.lastrowid, "username": username, "role": role}


def get_user_by_name(username):
    with connect() as con:
        row = con.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def create_session(user_id):
    token = secrets.token_hex(32)
    with connect() as con:
        con.execute("INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                    (token, user_id, now()))
    return token


def get_user_by_token(token):
    with connect() as con:
        row = con.execute("""
            SELECT users.id, users.username, users.role FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token = ?""", (token,)).fetchone()
    return dict(row) if row else None


def delete_session(token):
    with connect() as con:
        con.execute("DELETE FROM sessions WHERE token = ?", (token,))


def get_users():
    with connect() as con:
        rows = con.execute("""
            SELECT users.id, users.username, users.role, users.created_at,
                   COUNT(predictions.id) AS predictions
            FROM users LEFT JOIN predictions ON predictions.user_id = users.id
            GROUP BY users.id ORDER BY users.id""").fetchall()
    return [dict(r) for r in rows]


# ================= CREATE =================
def add_upload(user_id, filename, total_rows, ok_rows):
    with connect() as con:
        cur = con.execute(
            "INSERT INTO uploads (user_id, filename, total_rows, ok_rows, created_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, filename, total_rows, ok_rows, now()))
        return cur.lastrowid


PRED_COLS = ["country", "state", "district", "crop", "year", "area_harvested_ha",
             "annual_temp_c", "season_temp_c", "humidity_pct", "annual_rainfall_mm",
             "soil_type", "soil_ph", "soil_oc_pct", "soil_n_kg_ha",
             "predicted_yield_t_ha", "estimated_production_t"]


def _values(r):
    """one row dict -> values in PRED_COLS order (numbers as numbers)"""
    out = []
    for c in PRED_COLS:
        v = r[c]
        if c == "year":
            v = int(v)
        elif c not in ("country", "state", "district", "crop", "soil_type"):
            v = float(v)
        out.append(v)
    return out


def add_predictions(rows, user_id, source, upload_id=None):
    """rows = list of dicts with every column in PRED_COLS (inputs resolved + the prediction)"""
    names = ", ".join(PRED_COLS)
    marks = ", ".join("?" * (len(PRED_COLS) + 4))
    with connect() as con:
        con.executemany(
            f"INSERT INTO predictions (user_id, upload_id, source, {names}, created_at) VALUES ({marks})",
            [(user_id, upload_id, source, *_values(r), now()) for r in rows])
        return con.execute("SELECT last_insert_rowid()").fetchone()[0]   # id of the last row saved


# ================= READ =================
def get_history(user_id=None, limit=50):
    """user_id=None means admin: see everyone's predictions"""
    sql = """SELECT predictions.*, users.username FROM predictions
             JOIN users ON users.id = predictions.user_id"""
    args = []
    if user_id is not None:
        sql += " WHERE predictions.user_id = ?"
        args.append(user_id)
    sql += " ORDER BY predictions.id DESC LIMIT ?"
    args.append(limit)
    with connect() as con:
        rows = con.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def get_prediction(pred_id):
    with connect() as con:
        row = con.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    return dict(row) if row else None


def get_uploads(user_id=None):
    sql = """SELECT uploads.*, users.username FROM uploads
             JOIN users ON users.id = uploads.user_id"""
    args = []
    if user_id is not None:
        sql += " WHERE uploads.user_id = ?"
        args.append(user_id)
    sql += " ORDER BY uploads.id DESC"
    with connect() as con:
        rows = con.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def get_upload(upload_id):
    with connect() as con:
        row = con.execute("SELECT * FROM uploads WHERE id = ?", (upload_id,)).fetchone()
    return dict(row) if row else None


# ================= UPDATE =================
def update_prediction(pred_id, r):
    """r = new inputs (resolved) + new predicted values"""
    sets = ", ".join(f"{c} = ?" for c in PRED_COLS)
    with connect() as con:
        con.execute(f"UPDATE predictions SET {sets} WHERE id = ?", (*_values(r), pred_id))


# ================= DELETE =================
def delete_prediction(pred_id):
    with connect() as con:
        con.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))


def delete_upload(upload_id):
    """ON DELETE CASCADE also removes every prediction from this CSV"""
    with connect() as con:
        con.execute("DELETE FROM uploads WHERE id = ?", (upload_id,))
