"""Loading of config/models.yaml and per-run settings."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.environ.get("STOREBRIEF_CONFIG_DIR", ROOT / "config"))
DATA_DIR = Path(os.environ.get("STOREBRIEF_DATA_DIR", ROOT / "data"))
RUNS_DIR = Path(os.environ.get("STOREBRIEF_RUNS_DIR", ROOT / "runs"))
DEFAULT_DB = DATA_DIR / "retail.db"

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def load_dotenv(path: str | Path | None = None) -> None:
    """Minimal .env loader (KEY=value lines). Real environment variables win."""
    if os.environ.get("STOREBRIEF_NO_DOTENV"):
        return
    path = Path(path) if path else ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def expand_env(obj: Any) -> Any:
    """Replace ${VAR} and ${VAR:-default} in every string of a YAML tree."""
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    if isinstance(obj, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), obj)
    return obj


def _num(v: Any) -> float | None:
    if v is None or v == "":
        return None
    return float(v)


@dataclass(frozen=True)
class Price:
    input: float = 0.0          # USD per 1M uncached input tokens
    output: float = 0.0         # USD per 1M output tokens (thinking tokens included)
    cached_input: float | None = None  # USD per 1M input tokens served from the provider's prefix cache

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        cached_price = self.input if self.cached_input is None else self.cached_input
        uncached = max(input_tokens - cached_input_tokens, 0)
        return (uncached * self.input + cached_input_tokens * cached_price + output_tokens * self.output) / 1e6


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    provider: str
    model: str
    price: Price
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Profile:
    name: str
    small: str
    large: str
    judge: str
    embed: str = "hash"


@dataclass
class Settings:
    providers: dict[str, dict[str, Any]]
    models: dict[str, ModelSpec]
    profiles: dict[str, Profile]

    def model(self, alias: str) -> ModelSpec:
        if alias not in self.models:
            raise KeyError(f"Unknown model alias '{alias}'. Known: {sorted(self.models)}")
        return self.models[alias]

    def profile(self, name: str) -> Profile:
        if name not in self.profiles:
            raise KeyError(f"Unknown profile '{name}'. Known: {sorted(self.profiles)}")
        return self.profiles[name]


def load_settings(path: str | Path | None = None) -> Settings:
    load_dotenv()
    path = Path(path) if path else CONFIG_DIR / "models.yaml"
    raw = expand_env(yaml.safe_load(path.read_text(encoding="utf-8")))
    models = {}
    for alias, m in raw["models"].items():
        m = dict(m)
        p = m.pop("price", {}) or {}
        price = Price(input=_num(p.get("input")) or 0.0, output=_num(p.get("output")) or 0.0,
                      cached_input=_num(p.get("cached_input")))
        models[alias] = ModelSpec(alias=alias, provider=m.pop("provider"), model=m.pop("model"), price=price, extra=m)
    profiles = {name: Profile(name=name, **p) for name, p in raw["profiles"].items()}
    return Settings(providers=raw["providers"], models=models, profiles=profiles)


def resolve_profile(name: str | None) -> str:
    """'auto' (or nothing) -> 'openai' when an endpoint is configured, else the offline simulator."""
    load_dotenv()
    if name and name != "auto":
        return name
    return "openai" if os.environ.get("LLM_BASE_URL") else "offline"


def endpoint_label() -> str:
    """Base URL of the configured OpenAI-compatible endpoint, for logs and reports (never the key)."""
    from urllib.parse import urlparse
    u = urlparse(os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    return f"{u.scheme}://{u.netloc}{u.path}"


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())
