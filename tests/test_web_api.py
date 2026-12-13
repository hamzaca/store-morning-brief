import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from storebrief.appdb import AppDB
from storebrief.server import create_app

DAY = "2026-11-25"


@pytest.fixture()
def app(db_path, tmp_path):
    adb = AppDB(tmp_path / "app.db")
    adb.add_user("alice", "admin-pass-1", "admin")
    adb.add_user("bob", "manager-pass-1", "manager", "S03")
    return create_app(db_path, "offline", app_db=tmp_path / "app.db", cache_dir=tmp_path, web_dir=tmp_path / "none")


def client(app, username=None, password=None) -> TestClient:
    c = TestClient(app)
    if username:
        assert c.post("/api/login", json={"username": username, "password": password}).status_code == 200
    return c


def test_sign_in_is_required_and_passwords_are_checked(app):
    c = client(app)
    assert c.get("/api/meta").status_code == 401
    assert c.post("/api/login", json={"username": "alice", "password": "wrong"}).status_code == 401
    c = client(app, "alice", "admin-pass-1")
    assert c.get("/api/me").json() == {"username": "alice", "role": "admin", "store_id": None}
    c.post("/api/logout")
    assert c.get("/api/me").status_code == 401


def test_admin_generates_edits_and_publishes_and_the_manager_reads_only_that(app):
    admin, bob = client(app, "alice", "admin-pass-1"), client(app, "bob", "manager-pass-1")
    url = f"/api/briefs/S03/{DAY}"

    draft = admin.post(url + "/generate", json={"routing": "tiered"}).json()
    assert draft["published"] is False and draft["brief"]["actions"] and draft["run"]["metrics"]["recall"] > 0
    assert bob.get(url).status_code == 404                      # a draft is invisible to the store

    brief = draft["brief"]
    brief["headline"] = "Edited by the admin"
    brief["actions"] = brief["actions"][::-1]
    saved = admin.put(url, json={"brief": brief, "published": True, "updated_at": draft["updated_at"]}).json()
    assert [a["priority"] for a in saved["brief"]["actions"]] == list(range(1, len(brief["actions"]) + 1))
    assert saved["run"] is not None                             # editing keeps the trace

    seen = bob.get(url).json()
    assert seen["brief"]["headline"] == "Edited by the admin" and "run" not in seen
    row = next(s for s in admin.get(f"/api/briefs?date={DAY}").json() if s["store_id"] == "S03")
    assert row["brief"]["published"] is True and row["brief"]["updated_by"] == "alice"

    assert admin.put(url, json={"brief": {"headline": "x", "actions": []}, "published": True}).status_code == 422
    assert admin.post(url + "/generate", json={"routing": "nope"}).status_code == 400
    assert admin.get("/api/briefs/S03/1999-01-01").status_code == 400


def test_a_manager_is_confined_to_their_store(app):
    bob = client(app, "bob", "manager-pass-1")
    assert [s["store_id"] for s in bob.get("/api/meta").json()["stores"]] == ["S03"]
    assert bob.get(f"/api/stores/S03/data?date={DAY}").json()["staffing"]["store_id"] == "S03"
    assert bob.get(f"/api/stores/S01/data?date={DAY}").status_code == 403
    assert bob.get(f"/api/briefs/S01/{DAY}").status_code == 403
    assert bob.get(f"/api/briefs?date={DAY}").status_code == 403
    assert bob.post(f"/api/briefs/S03/{DAY}/generate", json={}).status_code == 403
    assert bob.put(f"/api/briefs/S03/{DAY}", json={"brief": {"headline": "x", "actions": []}, "published": True}).status_code == 403
    assert bob.get("/api/bench").status_code == 403


def test_activity_log_and_usage_ledger_record_who_did_what_and_what_it_cost(app):
    admin, bob = client(app, "alice", "admin-pass-1"), client(app, "bob", "manager-pass-1")
    url = f"/api/briefs/S03/{DAY}"
    draft = admin.post(url + "/generate", json={}).json()
    assert admin.put(url, json={"brief": draft["brief"], "published": True, "updated_at": draft["updated_at"]}).status_code == 200
    assert bob.get(url).status_code == 200                       # the store reads it: a read receipt
    assert bob.get("/api/admin/usage").status_code == 403         # and may not see the admin pages
    assert bob.get("/api/admin/logs").status_code == 403
    assert bob.get("/api/admin/models").status_code == 403

    u = admin.get("/api/admin/usage").json()
    cost = draft["run"]["cost"]
    assert u["total"]["calls"] == cost["calls"] and u["total"]["briefs"] == 1
    assert u["total"]["cost_usd"] == pytest.approx(cost["cost_usd"]) and u["total"]["input_tokens"] == cost["input_tokens"]
    assert [r["key"] for r in u["by_store"]] == ["S03"] and [r["key"] for r in u["by_user"]] == ["alice"]
    assert {r["key"] for r in u["by_model"]} == {"sim-small", "sim-large"} and u["by_model"][0]["provider"] == "sim"
    assert sum(r["cost_usd"] for r in u["by_agent"]) == pytest.approx(cost["cost_usd"])
    assert admin.get("/api/admin/usage?date_from=2000-01-01&date_to=2000-01-02").json()["total"]["calls"] == 0
    assert admin.get("/api/admin/usage?date_from=nope").status_code == 422

    logs = admin.get("/api/admin/logs").json()
    by_action = {e["action"]: e for e in logs["logs"]}
    assert {"Login", "GenerateBrief", "PublishBrief", "ViewBrief", "AccessDenied"} <= set(by_action)
    gen = by_action["GenerateBrief"]
    assert gen["status"] == "Success" and gen["username"] == "alice" and gen["store_id"] == "S03" and gen["ended"]
    assert gen["detail"]["llm_usage"]["calls"] == cost["calls"] and gen["detail"]["llm_usage"]["models"]
    assert gen["detail"]["llm_usage"]["input_tokens"] == cost["input_tokens"]
    assert by_action["ViewBrief"]["username"] == "bob" and by_action["AccessDenied"]["status"] == "Failed"

    only = admin.get("/api/admin/logs?username=bob&status=Failed").json()
    assert only["filtered_total"] == 3 and only["total"] == logs["total"] and {e["username"] for e in only["logs"]} == {"bob"}
    assert admin.get("/api/admin/logs?search=headline&limit=1").json()["logs"][0]["action"] == "PublishBrief"
    stats = admin.get("/api/admin/logs/stats").json()
    assert stats["total"] == logs["total"] and stats["failed"] == 3 and stats["daily"][-1]["n"] == stats["today"]
    assert {r["key"] for r in stats["per_user"]} == {"alice", "bob"}

    assert admin.post(url + "/generate", json={"routing": "nope"}).status_code == 400   # a refused run is logged too
    failed = admin.get("/api/admin/logs?action=GenerateBrief&status=Failed").json()["logs"]
    assert len(failed) == 1 and "nope" in failed[0]["detail"]["message"]

    assert admin.delete("/api/admin/logs?before=2000-01-01").json() == {"deleted": 0}
    tomorrow = "2999-01-01"
    assert admin.delete(f"/api/admin/logs?before={tomorrow}").json()["deleted"] >= logs["total"]
    assert [e["action"] for e in admin.get("/api/admin/logs").json()["logs"]] == ["PurgeLogs"]
    assert admin.get("/api/admin/usage").json()["total"]["calls"] == cost["calls"]       # the ledger is not the log


def test_repeated_failed_sign_ins_are_refused_for_a_while(app):
    c = client(app)
    for _ in range(5):
        assert c.post("/api/login", json={"username": "alice", "password": "wrong"}).status_code == 401
    assert c.post("/api/login", json={"username": "alice", "password": "admin-pass-1"}).status_code == 429
    assert c.post("/api/login", json={"username": "bob", "password": "manager-pass-1"}).status_code == 200   # others are not


def test_admin_chooses_the_models_and_the_routing(app):
    admin = client(app, "alice", "admin-pass-1")
    url = f"/api/briefs/S03/{DAY}"
    m = admin.get("/api/admin/models").json()
    assert m["active"]["small"]["alias"] == "sim-small" and m["active"]["large"]["model"] == "sim-large"
    assert "api_key" not in str(m) and m["routings"]["custom"] == m["routings"]["tiered"]
    assert admin.get("/api/meta").json()["default_routing"] == "tiered"

    # the cheap tier on a model of the catalogue, the strong tier on another model of the same provider, with its price
    new = {"tiers": {"small": {"alias": "sim-large"}, "large": {"model": "my-model", "input": 1.0, "output": 2.0}},
           "routing": "custom", "role_tiers": {"writer": "small", "sales": "large"}, "budget_usd": None,
           "critic": False, "cache": False, "max_investigations": 1}
    m = admin.put("/api/admin/models", json=new).json()
    assert m["active"]["small"]["model"] == "sim-large" and m["active"]["large"] == {
        "alias": "admin-large", "provider": "sim", "model": "my-model", "input": 1.0, "output": 2.0, "cached_input": None}
    assert m["routings"]["custom"]["writer"] == "small" and m["routings"]["custom"]["inventory"] == "small"
    assert admin.get("/api/meta").json()["default_routing"] == "custom"

    run = admin.post(url + "/generate", json={}).json()["run"]
    used = {a["role"]: a["model"] for a in run["agents"]}
    assert run["routing"] == "custom" and used["writer"] == "sim-large" and used["sales"] == "admin-large"
    assert "critic" not in used and run["cost"]["cache_hits"] == 0
    by_model = {r["key"]: r for r in admin.get("/api/admin/usage").json()["by_model"]}
    assert set(by_model) == {"sim-large", "my-model"}
    sales = next(r for r in admin.get("/api/admin/usage").json()["by_agent"] if r["key"] == "sales")
    assert sales["cost_usd"] == pytest.approx((sales["input_tokens"] * 1.0 + sales["output_tokens"] * 2.0) / 1e6)

    check = admin.post("/api/admin/models/check").json()["rows"]
    assert [r["tier"] for r in check] == ["small", "large"] and all(r["ok"] for r in check)
    assert admin.get("/api/admin/usage").json()["total"]["briefs"] == 1      # a check is not a brief

    for bad in ({"tiers": {"small": {"alias": "no-such-model"}}}, {"routing": "nope"},
                {"routing": "custom", "role_tiers": {"writer": "huge"}}, {"tiers": {"judge": {"alias": "sim-large"}}}):
        assert admin.put("/api/admin/models", json=bad).status_code == 400, bad
    assert admin.put("/api/admin/models", json={"max_investigations": 99}).status_code == 422
    assert admin.get("/api/admin/models").json()["settings"]["routing"] == "custom"   # refused settings change nothing
    changes = admin.get("/api/admin/logs?action=UpdateModelSettings").json()["logs"]
    assert len(changes) == 1 and changes[0]["detail"]["changed"]["routing"] == {"from": "tiered", "to": "custom"}


def test_a_generation_that_fails_is_still_billed_and_logged(app, monkeypatch):
    """The calls were made and paid for before the failure: the ledger must not lose them."""
    def boom(*a, **k):
        raise RuntimeError("scoring broke")
    monkeypatch.setattr("storebrief.server.score_run", boom)
    admin = client(app, "alice", "admin-pass-1")
    r = admin.post(f"/api/briefs/S03/{DAY}/generate", json={})
    assert r.status_code == 502 and "scoring broke" in r.json()["detail"]
    assert admin.get(f"/api/briefs/S03/{DAY}").status_code == 404           # nothing was saved
    used = admin.get("/api/admin/usage").json()["total"]
    assert used["calls"] > 0 and used["cost_usd"] > 0
    event = admin.get("/api/admin/logs?action=GenerateBrief").json()["logs"][0]
    assert event["status"] == "Failed" and "scoring broke" in event["detail"]["message"]
    assert event["detail"]["llm_usage"]["calls"] == used["calls"]
    monkeypatch.undo()
    assert admin.post(f"/api/briefs/S03/{DAY}/generate", json={}).status_code == 200   # and the store-day is not left locked


def test_a_save_does_not_replace_a_version_its_author_never_saw(app, tmp_path):
    """Two admins open the same brief. The second save must be refused, not win silently."""
    adb = AppDB(tmp_path / "app.db")
    adb.add_user("carol", "admin-pass-2", "admin")
    alice, carol = client(app, "alice", "admin-pass-1"), client(app, "carol", "admin-pass-2")
    url = f"/api/briefs/S03/{DAY}"
    opened = alice.post(url + "/generate", json={}).json()           # both now look at this version
    edit = lambda who, text, seen: who.put(url, json={
        "brief": {**opened["brief"], "headline": text}, "published": False, "updated_at": seen})

    first = edit(carol, "Carol's headline", opened["updated_at"])
    assert first.status_code == 200
    late = edit(alice, "Alice's headline", opened["updated_at"])     # written over a version that is gone
    assert late.status_code == 409 and "carol" in late.json()["detail"]
    assert alice.get(url).json()["brief"]["headline"] == "Carol's headline"
    assert edit(alice, "Alice's headline", None).status_code == 409  # "I saw no brief" is stale too
    refused = alice.get("/api/admin/logs?action=SaveBrief&status=Failed").json()["logs"]
    assert len(refused) == 2 and refused[0]["username"] == "alice"

    assert edit(alice, "Alice's headline", first.json()["updated_at"]).status_code == 200   # after seeing Carol's
    assert alice.get(url).json()["brief"]["headline"] == "Alice's headline"
    # a first brief written by hand has nothing to be stale against
    blank = alice.put(f"/api/briefs/S01/{DAY}", json={"brief": opened["brief"], "published": False, "updated_at": None})
    assert blank.status_code == 200
