"""What the web app stores (SQLite): users, sign-in sessions, the brief of each store-day,
the activity log, every LLM call the web app paid for, and the admin's settings.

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
from datetime import datetime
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
-- who did what (storebrief/logger.py). detail is a JSON object, already redacted.
CREATE TABLE IF NOT EXISTS activity(id INTEGER PRIMARY KEY, started TEXT NOT NULL, ended TEXT, username TEXT NOT NULL,
                                    action TEXT NOT NULL, status TEXT NOT NULL, store_id TEXT, detail TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS activity_started ON activity(started);
-- one row per LLM call made for the web app. activity_id is the action that paid for it.
CREATE TABLE IF NOT EXISTS llm_calls(id INTEGER PRIMARY KEY, ts TEXT NOT NULL, activity_id INTEGER, username TEXT NOT NULL,
                                     store_id TEXT, brief_date TEXT, role TEXT NOT NULL, alias TEXT NOT NULL,
                                     provider TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL,
                                     cached_input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
                                     cost_usd REAL NOT NULL, saved_usd REAL NOT NULL, cache TEXT NOT NULL,
                                     latency_ms REAL NOT NULL, escalated INTEGER NOT NULL, ok INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS llm_calls_ts ON llm_calls(ts);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

# What the usage dashboard can group by: name -> SQL expression (fixed here, never taken from a request).
USAGE_DIMS = {"store": "store_id", "model": "model", "agent": "role", "user": "username", "day": "substr(ts, 1, 10)"}
_USAGE_SUMS = ("COUNT(*) calls, COUNT(DISTINCT CASE WHEN store_id IS NOT NULL THEN activity_id END) briefs, "
               "SUM(input_tokens) input_tokens, SUM(cached_input_tokens) cached_input_tokens, "
               "SUM(output_tokens) output_tokens, SUM(cost_usd) cost_usd, SUM(saved_usd) saved_usd, "
               "SUM(cache != 'miss') cache_hits, SUM(NOT ok) invalid_outputs, SUM(escalated) escalations")


ANY = "*"   # save_brief(seen=ANY): replace the brief whatever its version


def now() -> str:
    """Local time to the millisecond: a brief's updated_at is also its version."""
    return datetime.now().isoformat(timespec="milliseconds")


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
                   run: dict | None = None, seen: str | None = ANY) -> bool:
        """Insert or replace the brief text. `run` (the pipeline trace) is kept when not given.

        `seen` is the updated_at of the version the author was editing (None: they saw no brief).
        A brief that someone else changed since is left alone and False is returned. The check and
        the write are one statement, so two saves at the same moment cannot both pass."""
        return bool(self._x(
            "INSERT INTO briefs VALUES(?,?,?,?,?,?,?) ON CONFLICT(store_id, brief_date) DO UPDATE SET "
            "brief=excluded.brief, run=COALESCE(excluded.run, briefs.run), published=excluded.published, "
            "updated_at=excluded.updated_at, updated_by=excluded.updated_by "
            "WHERE ?8 = '*' OR briefs.updated_at IS ?8 RETURNING store_id",
            (store_id, brief_date, json.dumps(brief), json.dumps(run) if run is not None else None,
             int(published), now(), by, seen)))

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

    # -- admin settings ---------------------------------------------------------
    def get_setting(self, key: str) -> Any | None:
        rows = self._x("SELECT value FROM settings WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else None

    def set_setting(self, key: str, value: Any) -> None:
        self._x("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, json.dumps(value)))

    # -- LLM usage ----------------------------------------------------------------
    def add_calls(self, rows: list[dict[str, Any]], *, username: str, activity_id: int | None = None,
                  store_id: str | None = None, brief_date: str | None = None) -> None:
        """Keep the ledger of one action. Each row is a CallRecord plus the provider and model behind its alias."""
        ts = now()
        with closing(sqlite3.connect(self.path)) as c, c:
            c.executemany(
                "INSERT INTO llm_calls(ts, activity_id, username, store_id, brief_date, role, alias, provider, model,"
                " input_tokens, cached_input_tokens, output_tokens, cost_usd, saved_usd, cache, latency_ms, escalated, ok)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(ts, activity_id, username, store_id, brief_date, r["role"], r["model"], r["provider"], r["model_name"],
                  r["input_tokens"], r["cached_input_tokens"], r["output_tokens"], r["cost_usd"], r["saved_usd"],
                  r["cache"], r["latency_ms"], int(r["escalated"]), int(r["ok"])) for r in rows])

    def usage(self, date_from: str | None = None, date_to: str | None = None) -> dict[str, Any]:
        """Calls, tokens and cost between two days (inclusive), in total and per store, model, agent, user and day."""
        where, args = "WHERE substr(ts, 1, 10) BETWEEN ? AND ?", (date_from or "0000", date_to or "9999")
        total = self._x(f"SELECT {_USAGE_SUMS} FROM llm_calls {where}", args)[0]
        out: dict[str, Any] = {"total": {k: v or 0 for k, v in total.items()}}
        for name, col in USAGE_DIMS.items():
            extra = ", MAX(provider) provider" if name == "model" else ""
            out[f"by_{name}"] = self._x(
                f"SELECT {col} key{extra}, {_USAGE_SUMS} FROM llm_calls {where} GROUP BY {col} "
                f"ORDER BY {'key' if name == 'day' else 'cost_usd DESC, calls DESC'}", args)
        return out
