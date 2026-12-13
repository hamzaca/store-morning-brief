"""Wiring: build a ready-to-run pipeline from a profile and a run config."""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .agents.pipeline import BriefPipeline
from .config import DEFAULT_DB, Price, Profile, Settings, load_settings
from .llm.client import CachePolicy, CostTracker, LLMClient, Router
from .llm.jsonutil import parse_json
from .tools.registry import ToolRegistry
from .tools.retail import RetailDB, RetailTools


@dataclass
class RunConfig:
    name: str = "default"
    routing: str = "tiered"
    cache: bool = True
    critic: bool = True
    max_investigations: int = 2
    budget_usd: float | None = None
    shared_prefix: bool = False      # same opening block in every agent's prompt, for provider prefix caching
    role_tiers: dict[str, str] | None = None   # routing 'custom': agent -> 'small' | 'large', over the tiered table

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Runtime:
    pipeline: BriefPipeline
    client: LLMClient
    tools: ToolRegistry
    db: RetailDB

    def close(self) -> None:
        self.client.close()


def build_runtime(profile: str, cfg: RunConfig, *, cache_dir: str | Path | None = None,
                  db_path: str | Path = DEFAULT_DB, settings: Settings | None = None) -> Runtime:
    settings = settings or load_settings()
    prof = settings.profile(profile)
    router = Router(cfg.routing, prof, cfg.role_tiers)
    policy = CachePolicy(llm=cfg.cache, tools=cfg.cache)
    client = LLMClient(settings, prof, cache_dir=cache_dir if cfg.cache else None, policy=policy)
    db = RetailDB(db_path)
    registry = ToolRegistry(RetailTools(db), cache=client.kv if policy.tools else None)
    pipe = BriefPipeline(client, router, registry, db, critic=cfg.critic,
                         max_investigations=cfg.max_investigations, budget_usd=cfg.budget_usd,
                         shared_prefix=cfg.shared_prefix)
    return Runtime(pipe, client, registry, db)


def apply_tier_models(settings: Settings, profile: str, tiers: dict[str, dict[str, Any]]) -> None:
    """Point tiers of a profile at other models (the web admin's choice). Changes `settings` in place.

    Each tier maps to {"alias": <a model of models.yaml>}, or to {"model": <name>, "input", "output",
    "cached_input"}: another model served by the provider the tier already uses, with its prices."""
    prof = settings.profile(profile)
    for tier, o in tiers.items():
        if o.get("alias"):
            alias = settings.model(o["alias"]).alias
        elif o.get("model"):
            alias = f"admin-{tier}"
            settings.models[alias] = replace(
                settings.model(getattr(prof, tier)), alias=alias, model=o["model"],
                price=Price(input=o.get("input") or 0.0, output=o.get("output") or 0.0, cached_input=o.get("cached_input")))
        else:
            continue
        prof = replace(prof, **{tier: alias})
    settings.profiles[profile] = prof


def check_tiers(settings: Settings, prof: Profile, tiers: tuple[str, ...] = ("small", "large", "judge"),
                tracker: CostTracker | None = None) -> list[dict[str, Any]]:
    """One tiny JSON request per tier: is the model reachable, does the key work, is the reply
    parseable JSON, what does a call cost? A model shared by two tiers is called once."""
    client = LLMClient(settings, prof)
    tracker = tracker or CostTracker()
    msgs = [{"role": "system", "content": "You are a health check. Reply with one JSON object only."},
            {"role": "user", "content": 'Reply exactly with {"ok": true, "answer": 42}'}]
    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for tier in tiers:
        spec = settings.model(getattr(prof, tier))
        if (spec.provider, spec.model) in seen:
            rows.append({**seen[(spec.provider, spec.model)], "tier": tier, "same_as_above": True})
            continue
        row: dict[str, Any] = {"tier": tier, "alias": spec.alias, "provider": spec.provider, "model": spec.model,
                               "ok": False, "same_as_above": False}
        t0 = time.perf_counter()
        try:
            res = client.chat(msgs, role="check", model_alias=spec.alias, tracker=tracker, max_output_tokens=200,
                              meta={"task": {}}, use_cache=False)
            try:
                obj = parse_json(res.text)
            except ValueError:
                obj = None
            prov = client.provider(spec)
            row.update(ok=isinstance(obj, dict) and obj.get("answer") == 42, input_tokens=res.record.input_tokens,
                       output_tokens=res.record.output_tokens, cost_usd=res.record.cost_usd, note=res.record.note,
                       reply=res.text[:200],
                       adapted=[n for n, on in (("no response_format", getattr(prov, "_no_response_format", False)),
                                                ("max_completion_tokens", getattr(prov, "_use_max_completion", False)),
                                                ("no temperature", getattr(prov, "_no_temperature", False))) if on])
            res.record.ok = row["ok"]
        except Exception as e:   # unreachable, bad key, unknown model: the row says why
            row["error"] = str(e)
        row["seconds"] = round(time.perf_counter() - t0, 1)
        seen[(spec.provider, spec.model)] = row
        rows.append(row)
    return rows
