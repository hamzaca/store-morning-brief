import json
import sqlite3
from datetime import date, timedelta

from storebrief.cache.store import KVCache
from storebrief.data.generate import generate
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


def test_every_promo_under_the_rule_is_in_the_ground_truth(db_path):
    """The answer key must match what the tool shows, or a correct agent is scored as wrong."""
    db = RetailDB(db_path)
    t = RetailTools(db)
    for store in db.stores():
        for day in range(17, 31):
            d = f"2026-11-{day}"
            shown = {p["sku"] for p in t.get_active_promos(store["store_id"], d)["promos"] if p["realised_uplift"] < 1.2}
            labelled = {i["sku"] for i in db.issues(store["store_id"], d) if i["type"] == "promo_underperform"}
            assert shown == labelled, (store["store_id"], d)


def test_tool_cache_is_not_shared_between_databases(db_path, tmp_path):
    other = tmp_path / "other.db"
    generate(other, seed=8)
    kv = KVCache(tmp_path / "kv.sqlite")
    args = {"store_id": "S03", "brief_date": "2026-11-25"}
    a = ToolRegistry(RetailTools(RetailDB(db_path)), cache=kv).call("get_stock", args, ["get_stock"])
    reg = ToolRegistry(RetailTools(RetailDB(other)), cache=kv)
    b = reg.call("get_stock", args, ["get_stock"])
    assert reg.cache_hits == 0 and a != b


def test_registry_survives_args_that_are_not_an_object(db_path):
    reg = ToolRegistry(RetailTools(RetailDB(db_path)))
    assert "missing arguments" in reg.call("get_staffing", "S01", ["get_staffing"])["error"]


def test_tools_say_so_when_the_store_day_or_sku_does_not_exist(db_path):
    """An empty list would read as "nothing to report": a wrong id must come back as an error the agent can fix."""
    t = RetailTools(RetailDB(db_path))
    for call in (lambda: t.get_stock("S99", "2026-11-25"), lambda: t.sales_vs_forecast("S03", "2031-01-01"),
                 lambda: t.get_active_promos("S99", "2026-11-25"), lambda: t.get_sku_history("S03", "NOPE", "2026-11-25"),
                 lambda: t.get_neighbor_stock("S03", "NOPE", "2026-11-25")):
        assert "error" in call()
    assert t.get_stock("S03", "2026-11-25", max_days_cover=-1) == {"store_id": "S03", "stock_date": "2026-11-24", "items": []}


def test_tools_keep_counts_sent_by_a_model_inside_bounds(db_path):
    t = RetailTools(RetailDB(db_path))
    assert len(t.sales_vs_forecast("S03", "2026-11-25", top_n=-1)["largest_deviations"]) == 1
    assert len(t.sales_vs_forecast("S03", "2026-11-25", top_n=10**6)["largest_deviations"]) == 40
    assert len(t.get_sku_history("S03", t.get_stock("S03", "2026-11-25", max_days_cover=99)["items"][0]["sku"],
                                 "2026-11-25", days=10**6)["history"]) <= 60
    assert t.get_local_events("Lyon", "2026-11-25", horizon_days=10**6)["to"] == "2026-12-09"
