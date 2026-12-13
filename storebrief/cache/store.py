"""Persistent caches on SQLite (no server needed, safe across threads).

KVCache       exact-match cache: LLM responses keyed by (model, messages, params),
              tool results keyed by (tool, args).
SemanticCache near-duplicate prompts by embedding similarity, with a numeric guard:
              a hit is only allowed when the numbers in the two prompts are identical,
              because "sales 120 vs forecast 40" and "sales 12 vs forecast 40" embed
              almost identically but need different answers.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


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
            " hits INTEGER DEFAULT 0, PRIMARY KEY (ns, key))"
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
            self._db.execute("UPDATE kv SET hits = hits + 1 WHERE ns=? AND key=?", (ns, key))
            self._db.commit()
            return json.loads(value)

    def set(self, ns: str, key: str, value: Any, ttl_s: float | None = None) -> None:
        ttl = ttl_s if ttl_s is not None else self.default_ttl_s
        expires = time.time() + ttl if ttl else None
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO kv (ns, key, value, created, expires, hits) VALUES (?,?,?,?,?,0)",
                (ns, key, json.dumps(value, ensure_ascii=False), time.time(), expires),
            )
            self._db.commit()

    def stats(self) -> dict[str, dict[str, int]]:
        with self._lock:
            rows = self._db.execute("SELECT ns, COUNT(*), SUM(hits) FROM kv GROUP BY ns").fetchall()
        return {ns: {"entries": n, "hits": int(h or 0)} for ns, n, h in rows}

    def close(self) -> None:
        with self._lock:
            self._db.close()


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> tuple[str, ...]:
    """Normalised multiset of the numbers in a text (used by the numeric guard)."""
    return tuple(sorted(str(float(n)) for n in _NUM.findall(text)))


class SemanticCache:
    def __init__(self, path: str | Path, embed: Callable[[str], np.ndarray], threshold: float = 0.95,
                 numeric_guard: bool = True):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.embed = embed
        self.threshold = threshold
        self.numeric_guard = numeric_guard
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS sem (ns TEXT, text TEXT, nums TEXT, vec BLOB, value TEXT, created REAL)"
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS sem_ns ON sem(ns)")
        self._db.commit()
        self.blocked_by_guard = 0

    def get(self, ns: str, text: str) -> tuple[Any, float] | None:
        q = self.embed(text)
        q = q / (np.linalg.norm(q) + 1e-12)
        nums = json.dumps(numbers_in(text))
        with self._lock:
            rows = self._db.execute("SELECT nums, vec, value FROM sem WHERE ns=?", (ns,)).fetchall()
        best, best_sim, best_nums = None, -1.0, None
        for r_nums, vec, value in rows:
            v = np.frombuffer(vec, dtype=np.float32)
            sim = float(v @ q)
            if sim > best_sim:
                best, best_sim, best_nums = value, sim, r_nums
        if best is None or best_sim < self.threshold:
            return None
        if self.numeric_guard and best_nums != nums:
            self.blocked_by_guard += 1
            return None
        return json.loads(best), best_sim

    def set(self, ns: str, text: str, value: Any) -> None:
        v = self.embed(text).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        with self._lock:
            self._db.execute(
                "INSERT INTO sem (ns, text, nums, vec, value, created) VALUES (?,?,?,?,?,?)",
                (ns, text, json.dumps(numbers_in(text)), v.astype(np.float32).tobytes(),
                 json.dumps(value, ensure_ascii=False), time.time()),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
