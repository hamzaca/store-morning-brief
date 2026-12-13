"""Tool registry: schemas for prompts, argument checking, result caching and
an evidence log (every number a tool returned during a brief)."""
from __future__ import annotations

import json
import os
import threading
from typing import Any

from ..cache.store import KVCache, stable_hash
from .retail import TOOL_SPECS, RetailTools


class ToolRegistry:
    def __init__(self, tools: RetailTools, cache: KVCache | None = None):
        self.tools = tools
        self.cache = cache
        self.calls = 0
        self.cache_hits = 0
        self._lock = threading.Lock()
        # part of every cache key: another database, or regenerated data, must not reuse old results
        self._db_id = [tools.db.path, os.path.getmtime(tools.db.path)]

    def schema_text(self, names: list[str]) -> str:
        lines = []
        for n in names:
            spec = TOOL_SPECS[n]
            params = ", ".join(f"{k}: {v}" for k, v in spec["params"].items())
            lines.append(f"- {n}({params})\n    {spec['description']}")
        return "\n".join(lines)

    def call(self, name: str, args: dict[str, Any], allowed: list[str], evidence: list[Any] | None = None) -> Any:
        if name not in allowed:
            return {"error": f"tool '{name}' is not available to this agent. Available: {allowed}"}
        spec = TOOL_SPECS[name]
        args = args if isinstance(args, dict) else {}   # models sometimes send a string or a list here
        clean = {k: v for k, v in args.items() if k in spec["params"]}
        missing = [k for k, v in spec["params"].items() if "optional" not in v and "default" not in v and k not in clean]
        if missing:
            return {"error": f"missing arguments {missing} for {name}"}
        key = stable_hash({"t": name, "a": clean, "db": self._db_id})
        with self._lock:
            self.calls += 1
        result = self.cache.get("tool", key) if self.cache is not None else None
        if result is not None:
            with self._lock:
                self.cache_hits += 1
        else:
            try:
                result = getattr(self.tools, name)(**clean)
            except Exception as e:  # tools must never crash the agent loop
                result = {"error": f"{type(e).__name__}: {e}"}
            if self.cache is not None and "error" not in result:
                self.cache.set("tool", key, result)
        if evidence is not None:
            evidence.append(result)
        return result


def compact(obj: Any) -> str:
    """Compact JSON for prompts: no spaces, so tool results cost fewer tokens."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
