import math

from storebrief.eval import stats
from storebrief.eval.judge import Judge
from storebrief.eval.metrics import match_issues, numeric_faithfulness, score_run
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
