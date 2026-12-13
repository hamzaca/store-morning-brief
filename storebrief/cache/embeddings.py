"""Embedding functions for the semantic cache.

hash   - feature hashing of word uni/bi-grams: offline, instant, good enough to
         catch rephrasings of the same templated prompt.
ollama - a real embedding model served locally (e.g. nomic-embed-text).
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Callable

import numpy as np

_TOKEN = re.compile(r"[a-zA-Z_]+|\d+(?:\.\d+)?")


def hash_embedder(dim: int = 1024) -> Callable[[str], np.ndarray]:
    def embed(text: str) -> np.ndarray:
        toks = [t.lower() for t in _TOKEN.findall(text)]
        feats = toks + [a + " " + b for a, b in zip(toks, toks[1:])]
        v = np.zeros(dim, dtype=np.float32)
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v
    return embed


def ollama_embedder(model: str, base_url: str = "http://localhost:11434") -> Callable[[str], np.ndarray]:
    from ..llm.providers import OllamaProvider
    prov = OllamaProvider("ollama-embed", base_url=base_url)

    @lru_cache(maxsize=4096)
    def _embed(text: str) -> tuple[float, ...]:
        return tuple(prov.embed(model, [text])[0])

    return lambda text: np.asarray(_embed(text), dtype=np.float32)


def openai_embedder(model: str, provider_cfg: dict) -> Callable[[str], np.ndarray]:
    from ..llm.providers import OpenAICompatProvider
    cfg = {k: v for k, v in provider_cfg.items() if k != "type"}
    prov = OpenAICompatProvider("llm-embed", **cfg)

    @lru_cache(maxsize=4096)
    def _embed(text: str) -> tuple[float, ...]:
        return tuple(prov.embed(model, [text])[0])

    return lambda text: np.asarray(_embed(text), dtype=np.float32)


def build_embedder(spec: str, providers: dict | None = None) -> Callable[[str], np.ndarray]:
    """hash | ollama:<model> | openai:<model> (uses the 'llm' OpenAI-compatible provider)."""
    if not spec or spec == "hash":
        return hash_embedder()
    if spec.startswith("openai:"):
        return openai_embedder(spec.split(":", 1)[1], (providers or {}).get("llm", {}))
    if spec.startswith("ollama:"):
        base = (providers or {}).get("ollama", {}).get("base_url", "http://localhost:11434")
        return ollama_embedder(spec.split(":", 1)[1], base)
    raise ValueError(f"Unknown embedder '{spec}'")
