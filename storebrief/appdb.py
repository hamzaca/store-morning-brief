"""What the web app stores (SQLite): users, sign-in sessions, and the brief of each store-day.

The retail database stays read-only; this one holds the editorial state: the brief
an admin generated, edited and published, and who may read it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from .config import DATA_DIR

APP_DB = DATA_DIR / "app.db"
ROLES = ("admin", "manager")
SESSION_SECONDS = 12 * 3600

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users(username TEXT PRIMARY KEY, role TEXT NOT NULL, store_id TEXT,
                                 salt BLOB NOT NULL, pw BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, username TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS briefs(store_id TEXT, brief_date TEXT, brief TEXT NOT NULL, run TEXT,
                                  published INTEGER NOT NULL, updated_at TEXT NOT NULL, updated_by TEXT NOT NULL,
                                  PRIMARY KEY(store_id, brief_date));
"""


def _hash_pw(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def _hash_token(token: str) -> str:   # a stolen database must not yield usable session cookies
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AppDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.executescript(_SCHEMA)

    def _x(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path)) as c, c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(sql, args).fetchall()]

    # -- users and sessions -----------------------------------------------------
    def add_user(self, username: str, password: str, role: str, store_id: str | None = None) -> None:
        """Create the user, or replace their password, role and store."""
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if (role == "manager") != bool(store_id):
            raise ValueError("a manager needs a store, an admin has none")
        if not username.strip() or len(password) < 8:
            raise ValueError("a user needs a name and a password of at least 8 characters")
        salt = secrets.token_bytes(16)
        self._x("INSERT OR REPLACE INTO users VALUES(?,?,?,?,?)",
                (username.strip(), role, store_id, salt, _hash_pw(password, salt)))
        self._x("DELETE FROM sessions WHERE username=?", (username.strip(),))

    def login(self, username: str, password: str) -> str | None:
        """A new session token if the password is right."""
        rows = self._x("SELECT salt, pw FROM users WHERE username=?", (username,))
        if not rows or not hmac.compare_digest(_hash_pw(password, rows[0]["salt"]), rows[0]["pw"]):
            return None
        token = secrets.token_urlsafe(32)
        self._x("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        self._x("INSERT INTO sessions VALUES(?,?,?)", (_hash_token(token), username, time.time() + SESSION_SECONDS))
        return token

    def logout(self, token: str) -> None:
        self._x("DELETE FROM sessions WHERE token_hash=?", (_hash_token(token),))

    def user_for(self, token: str) -> dict[str, Any] | None:
        rows = self._x("SELECT u.username, u.role, u.store_id FROM sessions s JOIN users u USING(username) "
                       "WHERE s.token_hash=? AND s.expires > ?", (_hash_token(token), time.time()))
        return rows[0] if rows else None

    # -- briefs -----------------------------------------------------------------
    def save_brief(self, store_id: str, brief_date: str, brief: dict, *, published: bool, by: str,
                   run: dict | None = None) -> None:
        """Insert or replace the brief text. `run` (the pipeline trace) is kept when not given."""
        self._x("INSERT INTO briefs VALUES(?,?,?,?,?,?,?) ON CONFLICT(store_id, brief_date) DO UPDATE SET "
                "brief=excluded.brief, run=COALESCE(excluded.run, briefs.run), published=excluded.published, "
                "updated_at=excluded.updated_at, updated_by=excluded.updated_by",
                (store_id, brief_date, json.dumps(brief), json.dumps(run) if run is not None else None,
                 int(published), time.strftime("%Y-%m-%dT%H:%M:%S"), by))

    def get_brief(self, store_id: str, brief_date: str) -> dict[str, Any] | None:
        rows = self._x("SELECT * FROM briefs WHERE store_id=? AND brief_date=?", (store_id, brief_date))
        if not rows:
            return None
        r = rows[0]
        return {**r, "brief": json.loads(r["brief"]), "run": json.loads(r["run"]) if r["run"] else None,
                "published": bool(r["published"])}

    def briefs_on(self, brief_date: str) -> dict[str, dict[str, Any]]:
        """store_id -> {published, headline, updated_at, updated_by} for every brief written for that day."""
        rows = self._x("SELECT store_id, brief, published, updated_at, updated_by FROM briefs WHERE brief_date=?",
                       (brief_date,))
        return {r["store_id"]: {"published": bool(r["published"]), "headline": json.loads(r["brief"])["headline"],
                                "updated_at": r["updated_at"], "updated_by": r["updated_by"]} for r in rows}
