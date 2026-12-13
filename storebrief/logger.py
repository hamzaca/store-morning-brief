"""Activity log: who did what, when, and how it ended. One row per user action, in data/app.db.

Every row has a status ("Ongoing", then "Success" or "Failed") and a JSON detail. A long
action is written when it starts and closed when it ends, so a brief that is still being
generated, or that died with the server, is visible as "Ongoing". Each event is also sent
to the "storebrief" logger, which `storebrief serve` prints on the console.

    with log.timed("alice", LogAction.GenerateBrief, store_id="S03", date="2026-11-25") as info:
        ...                          # an exception closes the row as Failed, with its message
        info["cost_usd"] = 0.012     # what the action learned goes into the detail
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from enum import Enum
from typing import Any

from .appdb import AppDB, now

logger = logging.getLogger("storebrief")

# "token" alone would also mask input_tokens and output_tokens, the numbers this log exists to keep
SENSITIVE_KEYS = ("password", "secret", "authorization", "api_key", "apikey", "cookie",
                  "access_token", "auth_token", "id_token", "refresh_token", "session_token", "bearer_token")
STATUSES = ("Ongoing", "Success", "Failed")


def redact(data: Any) -> Any:
    """Mask every value whose key looks like a credential, at any depth."""
    if isinstance(data, dict):
        return {k: "***" if str(k).lower() == "token" or any(s in str(k).lower() for s in SENSITIVE_KEYS) else redact(v)
                for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [redact(v) for v in data]
    return data


class LogAction(str, Enum):
    """One value per thing worth knowing afterwards. PascalCase, verb first."""
    # session
    Login = "Login"
    LoginFailure = "LoginFailure"
    Logout = "Logout"
    AccessDenied = "AccessDenied"        # a signed-in user asked for something their role does not allow
    # briefs
    ViewBrief = "ViewBrief"              # a store read its published brief: the read receipt
    GenerateBrief = "GenerateBrief"      # carries the models, tokens and cost of the run
    SaveBrief = "SaveBrief"              # edited text kept as a draft
    PublishBrief = "PublishBrief"
    UnpublishBrief = "UnpublishBrief"
    # administration
    UpdateModelSettings = "UpdateModelSettings"
    CheckModels = "CheckModels"
    PurgeLogs = "PurgeLogs"


class ActivityLog:
    def __init__(self, adb: AppDB, version: str = ""):
        self._x = adb._x
        self.version = version

    # -- write ------------------------------------------------------------------
    def add(self, username: str, action: LogAction, status: str = "Success", *, store_id: str | None = None,
            **detail: Any) -> int:
        """Write one event and return its id. `detail` is redacted before it is stored."""
        d = redact({"version": self.version, **detail})
        logger.log(logging.WARNING if status == "Failed" else logging.INFO, "user=%s action=%s status=%s store=%s %s",
                   username, action.value, status, store_id or "-", d.get("message", ""))
        # user names come from the sign-in form when a sign-in fails: keep them short
        return self._x("INSERT INTO activity(started, ended, username, action, status, store_id, detail) "
                       "VALUES(?,?,?,?,?,?,?) RETURNING id",
                       (now(), None if status == "Ongoing" else now(), (username or "anonymous")[:80], action.value,
                        status, store_id, json.dumps(d, default=str)))[0]["id"]

    def end(self, log_id: int, status: str, **detail: Any) -> None:
        """Close an Ongoing event, adding what was learned to its detail."""
        old = self._x("SELECT detail FROM activity WHERE id=?", (log_id,))
        d = {**(json.loads(old[0]["detail"]) if old else {}), **redact(detail)}
        self._x("UPDATE activity SET ended=?, status=?, detail=? WHERE id=?",
                (now(), status, json.dumps(d, default=str), log_id))
        logger.log(logging.WARNING if status == "Failed" else logging.INFO, "event=%s status=%s %s",
                   log_id, status, d.get("message", ""))

    @contextmanager
    def timed(self, username: str, action: LogAction, *, store_id: str | None = None,
              **detail: Any) -> Iterator[dict[str, Any]]:
        """Log the start now and the outcome on exit. The dict it yields carries the event's `id`;
        everything else put into it is added to the detail when the event closes."""
        t0 = time.perf_counter()
        info: dict[str, Any] = {"id": self.add(username, action, "Ongoing", store_id=store_id, **detail)}
        log_id = info["id"]
        try:
            yield info
        except BaseException as e:   # also a cancelled request: the row must not stay Ongoing
            info.pop("id", None)
            self.end(log_id, "Failed", **info, message=str(getattr(e, "detail", None) or e) or type(e).__name__,
                     seconds=round(time.perf_counter() - t0, 2))
            raise
        info.pop("id", None)
        self.end(log_id, "Success", **info, seconds=round(time.perf_counter() - t0, 2))

    # -- read -------------------------------------------------------------------
    def query(self, *, actions: list[str] | None = None, username: str | None = None, status: str | None = None,
              store_id: str | None = None, date_from: str | None = None, date_to: str | None = None,
              search: str | None = None, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        """Newest first. Returns {"logs": [...], "total": all rows, "filtered_total": rows matching the filters}."""
        where, args = ["substr(started, 1, 10) BETWEEN ? AND ?"], [date_from or "0000", date_to or "9999"]
        if actions:
            where.append(f"action IN ({','.join('?' * len(actions))})")
            args += actions
        for col, v in (("username", username), ("status", status), ("store_id", store_id)):
            if v:
                where.append(f"{col}=?")
                args.append(v)
        if search:
            where.append("(detail LIKE ? OR action LIKE ? OR username LIKE ? OR store_id LIKE ?)")
            args += [f"%{search}%"] * 4
        w = " AND ".join(where)
        rows = self._x(f"SELECT * FROM activity WHERE {w} ORDER BY id DESC LIMIT ? OFFSET ?", (*args, limit, offset))
        for r in rows:
            r["detail"] = json.loads(r["detail"])
        return {"logs": rows, "total": self._x("SELECT COUNT(*) n FROM activity")[0]["n"],
                "filtered_total": self._x(f"SELECT COUNT(*) n FROM activity WHERE {w}", tuple(args))[0]["n"]}

    def stats(self, days: int = 14) -> dict[str, Any]:
        """Totals, counts per user and per action, and a count per day over the last `days` days."""
        count = lambda where="1=1", args=(): self._x(f"SELECT COUNT(*) n FROM activity WHERE {where}", args)[0]["n"]
        group = lambda col: self._x(f"SELECT {col} key, COUNT(*) n, SUM(status='Failed') failed, MAX(started) last "
                                    f"FROM activity GROUP BY {col} ORDER BY n DESC")
        today = date.today()
        per_day = {r["key"]: r for r in self._x(
            "SELECT substr(started, 1, 10) key, COUNT(*) n, SUM(status='Failed') failed FROM activity "
            "WHERE started >= ? GROUP BY 1", ((today - timedelta(days=days - 1)).isoformat(),))}
        span = self._x("SELECT MIN(started) first, MAX(started) last FROM activity")[0]
        return {"total": count(), "today": count("started >= ?", (today.isoformat(),)),
                "failed": count("status='Failed'"), "ongoing": count("status='Ongoing'"),
                "first": span["first"], "last": span["last"],
                "per_user": group("username"), "per_action": group("action"),
                "daily": [{"date": d, "n": per_day.get(d, {}).get("n", 0), "failed": per_day.get(d, {}).get("failed", 0)}
                          for d in ((today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1))]}

    def recent_failures(self, username: str, seconds: float) -> int:
        """Failed sign-ins for this user name in the last `seconds`."""
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - seconds))
        return self._x("SELECT COUNT(*) n FROM activity WHERE action=? AND username=? AND started >= ?",
                       (LogAction.LoginFailure.value, username[:80], since))[0]["n"]

    # -- admin ------------------------------------------------------------------
    def purge(self, before: str) -> int:
        """Delete every event that started before the day `before` (YYYY-MM-DD). Returns how many."""
        return len(self._x("DELETE FROM activity WHERE started < ? RETURNING id", (date.fromisoformat(before).isoformat(),)))
