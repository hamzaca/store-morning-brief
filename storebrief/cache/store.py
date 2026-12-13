"""Persistent exact-match cache on SQLite (no server needed, safe across threads):
LLM responses keyed by (model, messages, params), tool results keyed by (tool, args, database).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class KVCache:
    def __init__(self, path: str | Path, default_ttl_s: float | None = None):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_s = default_ttl_s
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS kv (ns TEXT, key TEXT, value TEXT, created REAL, expires REAL,"
            " PRIMARY KEY (ns, key))"
        )
        self._db.commit()

    def get(self, ns: str, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT value, expires FROM kv WHERE ns=? AND key=?", (ns, key)).fetchone()
            if row is None:
                return None
            value, expires = row
            if expires is not None and expires < time.time():
                self._db.execute("DELETE FROM kv WHERE ns=? AND key=?", (ns, key))
                self._db.commit()
                return None
            return json.loads(value)

    def set(self, ns: str, key: str, value: Any, ttl_s: float | None = None) -> None:
        ttl = ttl_s if ttl_s is not None else self.default_ttl_s
        expires = time.time() + ttl if ttl else None
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO kv (ns, key, value, created, expires) VALUES (?,?,?,?,?)",
                (ns, key, json.dumps(value, ensure_ascii=False), time.time(), expires),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
