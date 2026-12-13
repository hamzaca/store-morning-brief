import json
import sqlite3
from datetime import date, timedelta

from storebrief.cache.store import KVCache
from storebrief.tools.registry import ToolRegistry
from storebrief.tools.retail import RetailDB, RetailTools


def test_ground_truth_is_visible_in_the_data(db_path):
    con = sqlite3.connect(db_path)
    issues = con.execute("SELECT store_id, date, type, sku FROM issues").fetchall()
    assert {t for _, _, t, _ in issues} >= {"stockout", "demand_spike", "promo_underperform", "staff_shortage",
                                             "local_event", "weather_shift"}
    for s, d, t, sku in issues:
        if t == "stockout":
            y = (date.fromisoformat(d) - timedelta(days=1)).isoformat()
            stock = con.execute("SELECT stock_end FROM daily WHERE store_id=? AND sku=? AND date=?", (s, sku, y)).fetchone()[0]
            assert stock == 0


def test_tools_resolve_yesterday_and_find_the_stockout(db_path):
    con = sqlite3.connect(db_path)
    s, d, sku = con.execute("SELECT store_id, date, sku FROM issues WHERE type='stockout' LIMIT 1").fetchone()
    t = RetailTools(RetailDB(db_path))
    stock = t.get_stock(s, d)
    assert stock["stock_date"] == (date.fromisoformat(d) - timedelta(days=1)).isoformat()
    assert any(i["sku"] == sku and i["closing_stock"] == 0 for i in stock["items"])
    donors = t.get_neighbor_stock(s, sku, d)["neighbors"]
    assert max(n["transferable_units"] for n in donors) > 0


def test_registry_validates_args_and_caches(db_path, tmp_path):
    reg = ToolRegistry(RetailTools(RetailDB(db_path)), cache=KVCache(tmp_path / "kv.sqlite"))
    allowed = ["get_staffing"]
    assert "error" in reg.call("get_stock", {"store_id": "S01", "brief_date": "2026-11-25"}, allowed)
    assert "error" in reg.call("get_staffing", {"store_id": "S01"}, allowed)         # missing brief_date
    ev = []
    a = reg.call("get_staffing", {"store_id": "S01", "brief_date": "2026-11-25", "junk": 1}, allowed, ev)
    b = reg.call("get_staffing", {"store_id": "S01", "brief_date": "2026-11-25"}, allowed, ev)
    assert a == b and reg.cache_hits == 1 and len(ev) == 2
    json.dumps(a)
