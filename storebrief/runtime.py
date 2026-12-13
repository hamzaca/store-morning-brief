"""Wiring: build a ready-to-run pipeline from a profile and a run config."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agents.pipeline import BriefPipeline
from .config import DEFAULT_DB, Settings, load_settings
from .llm.client import CachePolicy, LLMClient, Router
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
    policy = CachePolicy(llm=cfg.cache, tools=cfg.cache)
    client = LLMClient(settings, prof, cache_dir=cache_dir if cfg.cache else None, policy=policy)
    db = RetailDB(db_path)
    registry = ToolRegistry(RetailTools(db), cache=client.kv if policy.tools else None)
    router = Router(cfg.routing, prof)
    pipe = BriefPipeline(client, router, registry, db, critic=cfg.critic,
                         max_investigations=cfg.max_investigations, budget_usd=cfg.budget_usd,
                         shared_prefix=cfg.shared_prefix)
    return Runtime(pipe, client, registry, db)
