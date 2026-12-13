import time

import numpy as np
import pytest

from storebrief.cache.embeddings import hash_embedder
from storebrief.cache.store import KVCache, SemanticCache
from storebrief.config import Price, load_settings
from storebrief.llm.client import CachePolicy, CostTracker, LLMClient, Router
from storebrief.llm.jsonutil import parse_json


def test_parse_json_tolerates_fences_think_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>hmm {"x":0}</think> Sure: {"a": {"b": "}"}} trailing') == {"a": {"b": "}"}}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_price_bills_cached_tokens_at_cached_rate():
    p = Price(input=2.0, output=12.0, cached_input=0.2)
    assert p.cost(1_000_000, 0) == pytest.approx(2.0)
    assert p.cost(1_000_000, 0, cached_input_tokens=1_000_000) == pytest.approx(0.2)
    assert p.cost(0, 1_000_000) == pytest.approx(12.0)


def test_kv_cache_ttl(tmp_path):
    kv = KVCache(tmp_path / "kv.sqlite")
    kv.set("ns", "k", {"v": 1}, ttl_s=0.05)
    assert kv.get("ns", "k") == {"v": 1}
    time.sleep(0.08)
    assert kv.get("ns", "k") is None


def test_semantic_cache_numeric_guard(tmp_path):
    sc = SemanticCache(tmp_path / "s.sqlite", hash_embedder(), threshold=0.8)
    sc.set("ns", "sales of tennis balls were 120 against a forecast of 40", {"text": "spike"})
    assert sc.get("ns", "sales of tennis balls were 120 against a forecast of 40 units")[0] == {"text": "spike"}
    # nearly identical wording, different numbers: must NOT reuse the answer
    assert sc.get("ns", "sales of tennis balls were 12 against a forecast of 40") is None
    assert sc.blocked_by_guard == 1


def test_router_tiers_escalation_and_budget():
    s = load_settings()
    prof = s.profile("offline")
    r = Router("tiered", prof)
    assert r.model_for("sales") == prof.small and r.model_for("writer") == prof.large
    assert Router("cascade", prof).model_for("writer") == prof.small
    assert Router("cascade", prof).model_for("writer", escalated=True) == prof.large
    t = CostTracker(budget_usd=0.001)
    t.records.append(__import__("storebrief.llm.client", fromlist=["CallRecord"]).CallRecord("x", "m", cost_usd=0.0009))
    assert r.model_for("writer", t) == prof.small and t.events


def test_client_exact_cache_hit_costs_nothing(tmp_path):
    s = load_settings()
    client = LLMClient(s, s.profile("offline"), cache_dir=tmp_path, policy=CachePolicy(llm=True))
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Today's local context (bucketed):\n{}"}]
    t = CostTracker()
    a = client.chat(msgs, role="context", model_alias="sim-small", tracker=t, meta={"task": {"context": {}}})
    b = client.chat(msgs, role="context", model_alias="sim-small", tracker=t, meta={"task": {"context": {}}})
    assert a.text == b.text
    assert t.records[0].cost_usd > 0 and t.records[1].cost_usd == 0 and t.records[1].cache == "exact"
    assert t.records[1].saved_usd == pytest.approx(t.records[0].cost_usd + t.records[0].saved_usd)
