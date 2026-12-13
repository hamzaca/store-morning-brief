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
    saved = admin.put(url, json={"brief": brief, "published": True}).json()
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
