"""Provider-neutral request/response types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": str}


@dataclass
class LLMRequest:
    messages: list[Message]
    model: str                      # provider-side model name
    json_mode: bool = True
    temperature: float = 0.0
    max_output_tokens: int = 1500
    # Free-form metadata. Real providers ignore it; the offline simulator uses it
    # to know which agent is calling and what the task is.
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0    # tokens the provider served from its own prefix cache
    latency_ms: float = 0.0
    raw: Any = None


class Provider(Protocol):
    name: str

    def complete(self, req: LLMRequest) -> LLMResponse: ...


class LLMError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None, body: str = ""):
        super().__init__(msg)
        self.status = status
        self.body = body


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 chars/token) for providers that do not report usage."""
    return max(1, len(text) // 4)
