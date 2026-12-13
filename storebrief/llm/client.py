"""The single door every agent goes through to reach a model.

For each call, LLMClient:
  1. asks the Router which model this agent should use (tier, escalation, budget),
  2. looks up the exact-match cache, then the semantic cache (if enabled for the role),
  3. calls the provider and bills the tokens with the model's price
     (tokens served from the provider's prefix cache are billed at the cached price),
  4. writes the response back to the caches and appends a CallRecord to the tracker.

The CostTracker is per brief (one store-day); the caches are shared by all briefs of
a run, which is where most of the savings come from.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..cache.embeddings import build_embedder
from ..cache.store import KVCache, SemanticCache, stable_hash
from ..config import ModelSpec, Profile, Settings
from .base import LLMRequest, Message
from .providers import build_provider

AGENT_ROLES = ("sales", "inventory", "staffing", "context", "investigator", "writer", "critic")

# Which tier each agent gets under each routing strategy.
ROUTING: dict[str, dict[str, str]] = {
    "all_small": {r: "small" for r in AGENT_ROLES},
    "all_large": {r: "large" for r in AGENT_ROLES},
    # Narrow, well-scoped agents get the cheap model; open-ended reasoning gets the strong one.
    "tiered": {"sales": "small", "inventory": "small", "staffing": "small", "context": "small",
               "investigator": "large", "writer": "large", "critic": "small"},
    # Everything starts cheap; an agent escalates to the strong model only when its
    # output fails validation, or (writer) when the critic rejects the brief.
    "cascade": {r: "small" for r in AGENT_ROLES},
}


@dataclass
class CallRecord:
    role: str
    model: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    saved_usd: float = 0.0          # what this call would have cost without any cache
    cache: str = "miss"             # miss | exact | semantic
    latency_ms: float = 0.0
    escalated: bool = False
    ok: bool = True
    note: str = ""


@dataclass
class CostTracker:
    budget_usd: float | None = None
    records: list[CallRecord] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def event(self, msg: str) -> None:
        with self._lock:
            self.events.append(msg)

    @property
    def cost_usd(self) -> float:
        with self._lock:
            return sum(r.cost_usd for r in self.records)

    def over_budget(self, fraction: float = 1.0) -> bool:
        return self.budget_usd is not None and self.cost_usd >= self.budget_usd * fraction

    def summary(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        calls = len(recs)
        hits = sum(r.cache != "miss" for r in recs)
        by_role: dict[str, float] = {}
        by_model: dict[str, float] = {}
        for r in recs:
            by_role[r.role] = by_role.get(r.role, 0.0) + r.cost_usd
            by_model[r.model] = by_model.get(r.model, 0.0) + r.cost_usd
        return {
            "calls": calls,
            "cost_usd": sum(r.cost_usd for r in recs),
            "saved_usd": sum(r.saved_usd for r in recs),
            "input_tokens": sum(r.input_tokens for r in recs),
            "cached_input_tokens": sum(r.cached_input_tokens for r in recs),
            "output_tokens": sum(r.output_tokens for r in recs),
            "cache_hits": hits,
            "cache_hit_rate": hits / calls if calls else 0.0,
            "escalations": sum(r.escalated for r in recs),
            "invalid_outputs": sum(not r.ok for r in recs),
            "cost_by_role": by_role,
            "cost_by_model": by_model,
            "events": list(self.events),
        }

    def to_rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in self.records]


class Router:
    def __init__(self, strategy: str, profile: Profile):
        if strategy not in ROUTING:
            raise ValueError(f"Unknown routing '{strategy}'. Known: {sorted(ROUTING)}")
        self.strategy = strategy
        self.profile = profile

    @property
    def can_escalate(self) -> bool:
        return self.strategy == "cascade"

    def tier(self, role: str) -> str:
        if role == "judge":
            return "judge"
        return ROUTING[self.strategy].get(role, "large")

    def model_for(self, role: str, tracker: CostTracker | None = None, escalated: bool = False) -> str:
        tier = "large" if escalated else self.tier(role)
        if tracker is not None and tier == "large" and role != "judge" and tracker.over_budget(0.8):
            tracker.event(f"budget: {role} downgraded large->small at ${tracker.cost_usd:.5f}")
            tier = "small"
        return getattr(self.profile, tier)


@dataclass
class CachePolicy:
    llm: bool = False                 # exact-match response cache
    tools: bool = False               # tool result cache
    semantic_roles: tuple[str, ...] = ()  # roles allowed to use the semantic cache
    semantic_threshold: float = 0.95
    ttl_s: float | None = 24 * 3600   # retail data changes daily


@dataclass
class LLMResult:
    text: str
    model: str
    record: CallRecord


class LLMClient:
    def __init__(self, settings: Settings, profile: Profile, cache_dir: str | Path | None = None,
                 policy: CachePolicy | None = None):
        self.settings = settings
        self.profile = profile
        self.policy = policy or CachePolicy()
        self._providers: dict[str, Any] = {}
        self._plock = threading.Lock()
        self.kv: KVCache | None = None
        self.sem: SemanticCache | None = None
        if cache_dir and (self.policy.llm or self.policy.tools):
            self.kv = KVCache(Path(cache_dir) / "kv.sqlite", default_ttl_s=self.policy.ttl_s)
        if cache_dir and self.policy.semantic_roles:
            embed = build_embedder(profile.embed, settings.providers)
            self.sem = SemanticCache(Path(cache_dir) / "semantic.sqlite", embed, self.policy.semantic_threshold)

    # -- providers ---------------------------------------------------------
    def provider(self, spec: ModelSpec):
        with self._plock:
            if spec.provider not in self._providers:
                cfg = self.settings.providers[spec.provider]
                self._providers[spec.provider] = build_provider(spec.provider, cfg)
            return self._providers[spec.provider]

    # -- main entry ----------------------------------------------------------
    def chat(self, messages: list[Message], *, role: str, model_alias: str, tracker: CostTracker,
             json_mode: bool = True, temperature: float = 0.0, max_output_tokens: int = 1500,
             meta: dict[str, Any] | None = None, escalated: bool = False, use_cache: bool = True) -> LLMResult:
        spec = self.settings.model(model_alias)
        key = stable_hash({"m": spec.provider + "/" + spec.model, "msg": messages, "t": temperature, "j": json_mode})
        cacheable = use_cache and temperature == 0.0

        # 1) exact cache
        if cacheable and self.kv is not None and self.policy.llm:
            hit = self.kv.get("llm", key)
            if hit is not None:
                rec = CallRecord(role, model_alias, saved_usd=hit["cost_usd"], cache="exact", latency_ms=1.0,
                                 escalated=escalated)
                tracker.add(rec)
                return LLMResult(hit["text"], model_alias, rec)

        # 2) semantic cache (only for roles where a near-duplicate answer is acceptable)
        sem_ns = None
        if cacheable and self.sem is not None and role in self.policy.semantic_roles:
            sem_ns = f"{role}:{model_alias}:{stable_hash(messages[:-1])[:16]}"
            got = self.sem.get(sem_ns, messages[-1]["content"])
            if got is not None:
                val, sim = got
                rec = CallRecord(role, model_alias, saved_usd=val["cost_usd"], cache="semantic", latency_ms=5.0,
                                 escalated=escalated, note=f"sim={sim:.3f}")
                tracker.add(rec)
                return LLMResult(val["text"], model_alias, rec)

        # 3) provider call
        req = LLMRequest(messages=messages, model=spec.model, json_mode=json_mode, temperature=temperature,
                         max_output_tokens=max_output_tokens,
                         meta={**(meta or {}), "role": role, "alias": model_alias, **spec.extra})
        t0 = time.perf_counter()
        resp = self.provider(spec).complete(req)
        latency = resp.latency_ms or (time.perf_counter() - t0) * 1000
        cost = spec.price.cost(resp.input_tokens, resp.output_tokens, resp.cached_input_tokens)
        full = spec.price.cost(resp.input_tokens, resp.output_tokens, 0)
        rec = CallRecord(role, model_alias, resp.input_tokens, resp.cached_input_tokens, resp.output_tokens,
                         cost_usd=cost, saved_usd=full - cost, latency_ms=latency, escalated=escalated)
        tracker.add(rec)

        # 4) write back
        value = {"text": resp.text, "cost_usd": full}
        if cacheable and self.kv is not None and self.policy.llm:
            self.kv.set("llm", key, value)
        if sem_ns is not None and self.sem is not None:
            self.sem.set(sem_ns, messages[-1]["content"], value)
        return LLMResult(resp.text, model_alias, rec)

    def close(self) -> None:
        if self.kv:
            self.kv.close()
        if self.sem:
            self.sem.close()
