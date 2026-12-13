import csv
import json
import math
import os

import pytest

from storebrief.agents.prompts import RULES, system_prompt
from storebrief.eval import stats
from storebrief.eval.bench import calibrate, run_bench
from storebrief.eval.judge import Judge
from storebrief.eval.metrics import match_issues, numeric_faithfulness, score_run
from storebrief.llm.base import LLMError, LLMResponse, estimate_tokens
from storebrief.runtime import RunConfig, build_runtime


def test_offline_pipeline_end_to_end_and_warm_cache(db_path, tmp_path):
    rt = build_runtime("offline", RunConfig(routing="tiered", cache=True), cache_dir=tmp_path, db_path=db_path)
    cold = rt.pipeline.run("S03", "2026-11-25")
    assert cold.brief is not None and cold.cost["cost_usd"] > 0
    roles = {a["role"] for a in cold.agents}
    assert {"sales", "inventory", "staffing", "context", "writer"} <= roles
    m = score_run(cold.to_dict(), rt.db.issues("S03", "2026-11-25"), cold.evidence)
    assert m["recall"] > 0
    warm = rt.pipeline.run("S03", "2026-11-25")
    assert warm.cost["cost_usd"] == 0 and warm.cost["cache_hit_rate"] == 1.0
    assert warm.brief == cold.brief
    rt.close()


def test_match_issues_and_top_priority():
    issues = [{"type": "stockout", "sku": "A", "severity": 3}, {"type": "staff_shortage", "sku": None, "severity": 2}]
    acts = [{"issue_type": "stockout", "sku": "A"}, {"issue_type": "demand_spike", "sku": "B"}]
    m = match_issues(acts, issues)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["top_priority_hit"] == 1.0
    assert m["missed"] == ["staff_shortage:-"]


def test_numeric_faithfulness_catches_invented_numbers():
    evidence = [{"sales": 19, "forecast": 6.4}, {"neighbors": [{"store_id": "S04", "transferable_units": 37}]}]
    good = {"headline": "x", "actions": [{"action": "Transfer 30 units of FIT-003 from S04 before 11:00",
                                          "why": "sold 19 vs 6.4", "evidence": {}}]}
    bad = {"headline": "x", "actions": [{"action": "Transfer 30 units", "why": "sold 190 vs 64", "evidence": {}}]}
    assert numeric_faithfulness(good, evidence)["numeric_faithfulness"] == 1.0
    r = numeric_faithfulness(bad, evidence)
    assert r["numeric_faithfulness"] < 1 and 190.0 in r["unverified"]


def test_stats():
    a = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    b = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    t = stats.paired_test(a, b)
    assert t["diff"] == 1 and t["p_value"] < 0.01
    assert stats.paired_test(a, a)["p_value"] > 0.5
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert stats.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert stats.pareto_front([("cheap", 1, 3), ("best", 5, 5), ("bad", 6, 4)]) == ["cheap", "best"]
    assert math.isnan(stats.spearman([1, 1, 1], [1, 2, 3]))


class _FakeClient:
    """Always prefers whichever brief is shown first: a maximally position-biased judge."""
    def chat(self, msgs, **kw):
        from storebrief.llm.client import CallRecord
        class R:
            text = '{"winner": "A", "reason": "first one"}'
            record = CallRecord("judge", "x")
        return R()


def test_pairwise_swap_neutralises_position_bias():
    j = Judge(_FakeClient(), "x")
    out = j.pairwise({}, {"headline": "a", "actions": []}, {"headline": "b", "actions": []})
    assert out["winner"] == "tie" and out["consistent"] is False and out["orders"] == ["A", "A"]


def _staffing_replies(rt, reply):
    """Make the simulated staffing agent answer with `reply(req)` (None = the normal answer)."""
    prov = rt.client.provider(rt.client.settings.model("sim-small"))
    orig = prov.complete
    prov.complete = lambda req: (reply(req) if req.meta.get("role") == "staffing" else None) or orig(req)


def _staffing(run):
    return next(a for a in run.agents if a["role"] == "staffing")


def test_a_failed_model_call_costs_one_agent_not_the_brief(db_path):
    rt = build_runtime("offline", RunConfig(cache=False), db_path=db_path)

    def fail(req):
        raise LLMError("HTTP 429 from mock")
    _staffing_replies(rt, fail)
    run = rt.pipeline.run("S03", "2026-11-25")
    assert run.brief is not None and run.cost["cost_usd"] > 0       # the other agents' cost is still counted
    assert not _staffing(run)["ok"] and "429" in _staffing(run)["error"]
    rt.close()


def test_cascade_does_not_repeat_a_call_that_failed_on_the_large_model(db_path):
    """Cascade is for invalid answers. An endpoint that is down fails the same way for the large model."""
    rt = build_runtime("offline", RunConfig(routing="cascade", cache=False), db_path=db_path)
    attempts = []

    def fail(req):
        attempts.append(req.model)
        raise LLMError("HTTP 503 from mock")
    _staffing_replies(rt, fail)
    run = rt.pipeline.run("S03", "2026-11-25")
    assert attempts == ["sim-small"] and not _staffing(run)["ok"] and not _staffing(run)["escalated"]
    assert not any("staffing escalated" in e for e in run.cost["events"])
    _staffing_replies(rt, lambda req: LLMResponse("not json", 10, 5))      # an invalid answer still escalates
    assert any("staffing escalated" in e for e in rt.pipeline.run("S03", "2026-11-25").cost["events"])
    rt.close()


@pytest.mark.parametrize("calls", [
    {"name": "get_staffing", "args": {"store_id": "S03", "brief_date": "2026-11-25"}},   # one call, no list
    [{"name": "get_staffing", "args": "S03"}],                                            # args not an object
])
def test_odd_tool_call_shapes_do_not_crash_the_agent(db_path, calls):
    rt = build_runtime("offline", RunConfig(cache=False), db_path=db_path)

    def odd(req):
        if not any(m["content"].startswith("TOOL_RESULTS:") for m in req.messages):
            return LLMResponse(json.dumps({"thought": "x", "tool_calls": calls}), 10, 10)
    _staffing_replies(rt, odd)
    run = rt.pipeline.run("S03", "2026-11-25")
    assert run.brief is not None and _staffing(run)["ok"]
    rt.close()


def test_a_date_outside_the_data_is_a_clear_error(db_path):
    rt = build_runtime("offline", RunConfig(cache=False), db_path=db_path)
    with pytest.raises(ValueError, match="2026-12-05"):
        rt.pipeline.run("S03", "2026-12-05")
    rt.close()


def test_a_failed_judge_call_means_not_judged():
    class Down:
        def chat(self, msgs, **kw):
            raise LLMError("HTTP 429 from mock")
    j = Judge(Down(), "x")
    brief = {"headline": "a", "actions": []}
    assert j.rubric({}, {"headline": "a", "actions": [1]}) is None
    assert j.pairwise({}, brief | {"actions": [1]}, brief | {"actions": [2]}) == {"winner": "tie", "consistent": False,
                                                                                 "orders": [None, None]}


def test_bench_writes_a_report_and_calibrate_reads_the_labels(db_path, tmp_path):
    out = run_bench("config/bench.yaml", profile="offline", db_path=db_path, out_dir=tmp_path, limit=2,
                    only=["tiered+cache"], log=lambda *_: None)
    summary = json.loads((out / "summary.json").read_text())
    assert "<html" in (out / "report.html").read_text(encoding="utf-8")
    assert set(summary["configs"]) == {"all_large", "tiered+cache", "tiered+cache (rerun)"}
    assert summary["judge_calibration"]["n"] == 4                    # 2 configs x 2 store-days, reruns not counted
    with open(out / "to_label.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and not any("(rerun)" in r["config"] for r in rows)
    for r, grade in zip(rows, ["5", "4", "4.5", "0"]):               # the last two are not usable grades
        r["human_overall_1to5"] = grade
    with open(out / "to_label.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert calibrate(out, out / "to_label.csv")["n"] == 2


def test_shared_prefix_is_the_same_for_every_agent_and_gets_cached(db_path):
    rt = build_runtime("offline", RunConfig(cache=False, shared_prefix=True), db_path=db_path)
    prompts = [system_prompt(r, rt.tools.schema_text, shared_prefix=True) for r in RULES]
    common = os.path.commonprefix(prompts)
    assert common.endswith("## Your role\nYou are the ")           # everything before the role is shared
    assert estimate_tokens(common) >= 1100                         # above the usual 1,024-token caching minimum
    assert system_prompt("sales", rt.tools.schema_text).startswith("You are the SALES ANALYST")   # default unchanged
    shared = rt.pipeline.run("S03", "2026-11-25").cost
    rt.close()
    rt = build_runtime("offline", RunConfig(cache=False), db_path=db_path)
    compact = rt.pipeline.run("S03", "2026-11-25").cost
    rt.close()
    assert shared["input_tokens"] > compact["input_tokens"]         # the price: longer prompts
    assert shared["cached_input_tokens"] > 5 * max(compact["cached_input_tokens"], 1)
