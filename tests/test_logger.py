import pytest

from storebrief.appdb import AppDB
from storebrief.logger import ActivityLog, LogAction, redact


def test_redact_masks_credentials_at_any_depth():
    assert redact({"user": "a", "Password": "p", "nested": [{"api_key": "k", "n": 1}], "auth_token": "t", "token": "t",
                   "input_tokens": 12}) == {
        "user": "a", "Password": "***", "nested": [{"api_key": "***", "n": 1}], "auth_token": "***", "token": "***",
        "input_tokens": 12}                       # token counts are numbers to keep, not credentials


def test_timed_closes_the_event_with_its_outcome(tmp_path):
    log = ActivityLog(AppDB(tmp_path / "app.db"), "1.2.3")
    with log.timed("alice", LogAction.GenerateBrief, store_id="S03", date="2026-11-25", api_key="secret") as info:
        assert log.query()["logs"][0]["status"] == "Ongoing" and log.stats()["ongoing"] == 1
        info["cost_usd"] = 0.5
    with pytest.raises(RuntimeError):
        with log.timed("alice", LogAction.CheckModels):
            raise RuntimeError("endpoint down")
    failed, ok = log.query()["logs"]
    assert ok["status"] == "Success" and ok["ended"] and ok["store_id"] == "S03"
    assert ok["detail"] == {"version": "1.2.3", "date": "2026-11-25", "api_key": "***", "cost_usd": 0.5,
                            "seconds": ok["detail"]["seconds"]}
    assert failed["status"] == "Failed" and failed["detail"]["message"] == "endpoint down"
    assert log.stats()["failed"] == 1 and log.stats()["ongoing"] == 0
