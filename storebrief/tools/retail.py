"""Read-only retail tools the agents can call.

Design choices that matter for agents (and for cost):
- Tools take the *brief date* and resolve "yesterday" themselves, so a model
  never has to do date arithmetic (a classic source of wrong tool calls).
- Outputs are small, pre-aggregated and pre-sorted (top-N, low-stock only), so
  tool results do not flood the context window with rows nobody reads.
- Every number an agent may quote comes from a tool, which lets the evaluator
  check numeric faithfulness afterwards.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_local = threading.local()


class RetailDB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if not Path(self.path).exists():
            raise FileNotFoundError(f"{self.path} not found. Run `storebrief gen-data` first.")

    def con(self) -> sqlite3.Connection:
        cons = getattr(_local, "cons", None)
        if cons is None:
            cons = _local.cons = {}
        if self.path not in cons:
            # as_uri() handles Windows drive letters and spaces ("store morning brief" -> %20)
            uri = Path(self.path).resolve().as_uri() + "?mode=ro"
            c = sqlite3.connect(uri, uri=True, check_same_thread=False)
            c.row_factory = sqlite3.Row
            cons[self.path] = c
        return cons[self.path]

    def q(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.con().execute(sql, args).fetchall()]

    # -- helpers used outside the agent tools ---------------------------------
    def stores(self) -> list[dict[str, Any]]:
        return self.q("SELECT store_id, name, city, region FROM stores ORDER BY store_id")

    def issues(self, store_id: str, brief_date: str) -> list[dict[str, Any]]:
        rows = self.q("SELECT * FROM issues WHERE store_id=? AND date=? ORDER BY severity DESC", (store_id, brief_date))
        for r in rows:
            r["detail"] = json.loads(r["detail"])
        return rows


def _yesterday(brief_date: str) -> str:
    return (date.fromisoformat(brief_date) - timedelta(days=1)).isoformat()


def _cover(stock: float, forecast: float) -> float:
    return round(stock / forecast, 1) if forecast > 0 else 99.0


def _clamp(v: Any, lo: int, hi: int) -> int:
    """A count sent by a model, kept inside what the tool is meant to return (top_n=-1 would return every row but one)."""
    return max(lo, min(hi, int(v)))


class RetailTools:
    def __init__(self, db: RetailDB):
        self.db = db

    def _no_day(self, store_id: str, day: str) -> dict | None:
        """An error when the store has no rows for that day. Without it a wrong store id or a date outside
        the data returns an empty list, which an agent reads as "nothing to report"."""
        if self.db.q("SELECT 1 FROM daily WHERE store_id=? AND date=? LIMIT 1", (store_id, day)):
            return None
        return {"error": f"no data for store {store_id} on {day}: check the store id and the brief date"}

    def get_store_info(self, store_id: str) -> dict:
        r = self.db.q("SELECT * FROM stores WHERE store_id=?", (store_id,))
        if not r:
            return {"error": f"unknown store {store_id}"}
        s = r[0]
        s["neighbors"] = json.loads(s["neighbors"])
        return s

    def sales_vs_forecast(self, store_id: str, brief_date: str, top_n: int = 8) -> dict:
        y = _yesterday(brief_date)
        if err := self._no_day(store_id, y):
            return err
        rows = self.db.q(
            "SELECT d.sku, p.name, p.category, d.forecast, d.sales, d.stock_end FROM daily d JOIN products p USING (sku)"
            " WHERE d.store_id=? AND d.date=?", (store_id, y))
        promo = {r["sku"] for r in self.db.q(
            "SELECT sku FROM promos WHERE store_id=? AND start<=? AND end>=?", (store_id, y, y))}
        for r in rows:
            r["ratio"] = round(r["sales"] / r["forecast"], 2) if r["forecast"] else None
            r["delta_units"] = round(r["sales"] - r["forecast"], 1)
            r["on_promo"] = r["sku"] in promo
        rows.sort(key=lambda r: -abs(math.log(max(r["sales"], 0.5) / max(r["forecast"], 0.5))))
        total_s = sum(r["sales"] for r in rows)
        total_f = sum(r["forecast"] for r in rows)
        top = [{k: r[k] for k in ("sku", "name", "category", "forecast", "sales", "ratio", "delta_units", "on_promo")}
               for r in rows[: _clamp(top_n, 1, 40)]]
        return {"store_id": store_id, "sales_date": y, "store_total_sales_units": total_s,
                "store_total_forecast_units": round(total_f, 1), "largest_deviations": top}

    def get_stock(self, store_id: str, brief_date: str, sku: str | None = None, max_days_cover: float = 2.0) -> dict:
        y = _yesterday(brief_date)
        if err := self._no_day(store_id, y):
            return err
        args: tuple = (store_id, y)
        sql = ("SELECT d.sku, p.name, d.stock_end, d.forecast FROM daily d JOIN products p USING (sku)"
               " WHERE d.store_id=? AND d.date=?")
        if sku:
            sql += " AND d.sku=?"
            args += (sku,)
        out = []
        for r in self.db.q(sql, args):
            cov = _cover(r["stock_end"], r["forecast"])
            if sku or cov <= float(max_days_cover):
                out.append({"sku": r["sku"], "name": r["name"], "closing_stock": r["stock_end"],
                            "daily_forecast": r["forecast"], "days_of_cover": cov})
        out.sort(key=lambda r: r["days_of_cover"])
        return {"store_id": store_id, "stock_date": y, "items": out}

    def get_neighbor_stock(self, store_id: str, sku: str, brief_date: str) -> dict:
        y = _yesterday(brief_date)
        info = self.get_store_info(store_id)
        if "error" in info:
            return info
        out = []
        for nb in info["neighbors"]:
            r = self.db.q("SELECT d.stock_end, d.forecast, s.name, s.city FROM daily d JOIN stores s USING (store_id)"
                          " WHERE d.store_id=? AND d.sku=? AND d.date=?", (nb, sku, y))
            if r:
                r = r[0]
                cov = _cover(r["stock_end"], r["forecast"])
                spare = max(0, int(r["stock_end"] - 5 * r["forecast"]))   # keep 5 days for the donor store
                out.append({"store_id": nb, "name": r["name"], "city": r["city"], "closing_stock": r["stock_end"],
                            "days_of_cover": cov, "transferable_units": spare})
        if not out:   # an empty list would read as "no neighbour can help"
            return {"error": f"no stock rows for sku {sku} on {y} in the stores near {store_id}: check the sku"}
        return {"sku": sku, "stock_date": y, "neighbors": out}

    def get_sku_history(self, store_id: str, sku: str, brief_date: str, days: int = 10) -> dict:
        end = _yesterday(brief_date)
        start = (date.fromisoformat(end) - timedelta(days=_clamp(days, 1, 60) - 1)).isoformat()
        rows = self.db.q("SELECT date, forecast, sales, stock_end AS closing_stock FROM daily"
                         " WHERE store_id=? AND sku=? AND date BETWEEN ? AND ? ORDER BY date", (store_id, sku, start, end))
        if not rows:
            return {"error": f"no history for sku {sku} at store {store_id} before {brief_date}: check the sku and the date"}
        return {"store_id": store_id, "sku": sku, "history": rows}

    def get_active_promos(self, store_id: str, brief_date: str) -> dict:
        y = _yesterday(brief_date)
        if err := self._no_day(store_id, y):
            return err
        rows = self.db.q(
            "SELECT pr.sku, p.name, pr.discount_pct, pr.expected_uplift, pr.start, pr.end, d.forecast, d.sales"
            " FROM promos pr JOIN products p USING (sku) JOIN daily d ON d.store_id=pr.store_id AND d.sku=pr.sku AND d.date=?"
            " WHERE pr.store_id=? AND pr.start<=? AND pr.end>=?", (y, store_id, y, y))
        for r in rows:
            baseline = r["forecast"] / r["expected_uplift"] if r["expected_uplift"] else 0
            r["realised_uplift"] = round(r["sales"] / baseline, 2) if baseline else None
        return {"store_id": store_id, "sales_date": y, "promos": rows}

    def get_staffing(self, store_id: str, brief_date: str) -> dict:
        r = self.db.q("SELECT required_hours, planned_hours FROM staffing WHERE store_id=? AND date=?", (store_id, brief_date))
        if not r:
            return {"error": "no staffing data"}
        r = r[0]
        gap = r["planned_hours"] - r["required_hours"]
        return {"store_id": store_id, "date": brief_date, "required_hours": r["required_hours"],
                "planned_hours": r["planned_hours"], "gap_hours": round(gap, 1),
                "gap_pct": round(100 * gap / r["required_hours"], 1) if r["required_hours"] else 0.0}

    def get_weather(self, city: str, brief_date: str) -> dict:
        rows = self.db.q("SELECT date, temp_c, rain_mm, condition FROM weather WHERE city=? AND date IN (?,?) ORDER BY date",
                         (city, _yesterday(brief_date), brief_date))
        if len(rows) < 2:
            return {"error": f"no weather for {city}"}
        y, t = rows
        return {"city": city, "today": t, "yesterday": y, "temp_change_c": round(t["temp_c"] - y["temp_c"], 1)}

    def get_local_events(self, city: str, brief_date: str, horizon_days: int = 1) -> dict:
        end = (date.fromisoformat(brief_date) + timedelta(days=_clamp(horizon_days, 0, 14))).isoformat()
        rows = self.db.q("SELECT date, name, kind, impact, categories FROM events WHERE city=? AND date BETWEEN ? AND ?"
                         " ORDER BY date", (city, brief_date, end))
        for r in rows:
            r["categories"] = json.loads(r["categories"])
        return {"city": city, "from": brief_date, "to": end, "events": rows}


TOOL_SPECS: dict[str, dict[str, Any]] = {
    "get_store_info": {"description": "Store name, city, region and the 3 nearest stores.",
                       "params": {"store_id": "string"}},
    "sales_vs_forecast": {"description": "Yesterday's per-SKU sales vs forecast for the store, sorted by largest deviation. "
                                         "ratio = sales/forecast; on_promo flags SKUs on promotion.",
                          "params": {"store_id": "string", "brief_date": "YYYY-MM-DD", "top_n": "int (default 8)"}},
    "get_stock": {"description": "Yesterday's closing stock. Without sku: only SKUs with days_of_cover <= max_days_cover "
                                 "(stock-outs have 0). With sku: that SKU only.",
                  "params": {"store_id": "string", "brief_date": "YYYY-MM-DD", "sku": "string (optional)",
                             "max_days_cover": "float (default 2.0)"}},
    "get_neighbor_stock": {"description": "Closing stock of one SKU in the 3 nearest stores, with transferable_units "
                                          "(what a donor can send while keeping 5 days of cover).",
                           "params": {"store_id": "string", "sku": "string", "brief_date": "YYYY-MM-DD"}},
    "get_sku_history": {"description": "Daily forecast, sales and closing stock of one SKU over the last N days.",
                        "params": {"store_id": "string", "sku": "string", "brief_date": "YYYY-MM-DD", "days": "int (default 10)"}},
    "get_active_promos": {"description": "Promotions active yesterday with expected vs realised uplift.",
                          "params": {"store_id": "string", "brief_date": "YYYY-MM-DD"}},
    "get_staffing": {"description": "Today's planned vs required staff hours (negative gap = understaffed).",
                     "params": {"store_id": "string", "brief_date": "YYYY-MM-DD"}},
    "get_weather": {"description": "Today's and yesterday's weather for a city.",
                    "params": {"city": "string", "brief_date": "YYYY-MM-DD"}},
    "get_local_events": {"description": "Events in the city from today to today+horizon_days, with impact and sport categories.",
                         "params": {"city": "string", "brief_date": "YYYY-MM-DD", "horizon_days": "int (default 1)"}},
}
