"""Real LLM providers over plain HTTP (stdlib only, no SDKs).

- OllamaProvider:       local models (http://localhost:11434)
- OpenAICompatProvider: OpenAI, LM Studio, vLLM, OpenRouter, Mistral... anything with /v1/chat/completions
- GeminiProvider:       Google Gemini API (generativelanguage.googleapis.com)

Every provider returns token usage, including tokens served from the
provider's own prefix cache when the API reports them, so cost accounting is exact.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from .base import LLMError, LLMRequest, LLMResponse, estimate_tokens


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 300) -> dict:
    """POST JSON with retries on 429/5xx and network errors. Every failure is raised as LLMError."""
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **(headers or {})})
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:1500]
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                # shortcut: a Retry-After given as an HTTP date is ignored, upgrade if a provider sends one
                wait = e.headers.get("Retry-After") or ""
                time.sleep(min(float(wait), 60) if wait.replace(".", "", 1).isdigit() else 4 ** attempt)
                last_err = LLMError(f"HTTP {e.code} from {url}: {detail[:400]}", e.code, detail)
                continue
            raise LLMError(f"HTTP {e.code} from {url}: {detail[:400]}", e.code, detail) from e
        except (OSError, ValueError, http.client.HTTPException) as e:   # unreachable, reset, timeout, non-JSON body
            last_err = LLMError(f"Request to {url} failed: {type(e).__name__}: {getattr(e, 'reason', e)}")
            if isinstance(e, TimeoutError):   # the read already waited `timeout` seconds: do not wait again
                break
            if attempt < 3:
                time.sleep(1 + attempt)
    raise last_err or LLMError(f"Request to {url} failed")


class OllamaProvider:
    def __init__(self, name: str, base_url: str = "http://localhost:11434", think: bool = False, **_: Any):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.think = think

    def complete(self, req: LLMRequest) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": req.model,
            "messages": req.messages,
            "stream": False,
            "think": self.think,
            "options": {"temperature": req.temperature, "num_predict": req.max_output_tokens},
        }
        if req.json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        data = _post_json(f"{self.base_url}/api/chat", payload)
        latency = (time.perf_counter() - t0) * 1000
        text = data.get("message", {}).get("content", "")
        return LLMResponse(
            text=text,
            input_tokens=int(data.get("prompt_eval_count") or estimate_tokens(json.dumps(req.messages))),
            output_tokens=int(data.get("eval_count") or estimate_tokens(text)),
            latency_ms=latency,
            truncated=data.get("done_reason") == "length",
        )


class OpenAICompatProvider:
    """Any server that speaks the OpenAI Chat Completions API: pass a base URL and a key.

    Servers differ in small ways, so the adapter learns from the first 400 error
    and retries once without the offending parameter, then remembers it:
      - response_format json_object not supported  -> plain prompt (the agents ask for JSON anyway)
      - max_tokens rejected (reasoning models)     -> max_completion_tokens
      - temperature rejected (reasoning models)    -> server default
    """

    def __init__(self, name: str, base_url: str, api_key: str | None = None, api_key_env: str | None = None,
                 json_mode: str = "auto", auth_header: str = "bearer", headers: dict[str, str] | None = None,
                 timeout: float = 300, **_: Any):
        if not base_url:
            raise LLMError(f"Provider '{name}' has no base URL (set LLM_BASE_URL or pass --base-url)")
        self.name = name
        self.base_url = base_url.rstrip("/")
        key = api_key or (os.environ.get(api_key_env, "") if api_key_env else "")
        if api_key_env and not key:
            raise LLMError(f"Provider '{name}' needs the environment variable {api_key_env}")
        self.headers = dict(headers or {})
        if key:
            if str(auth_header).lower() == "api-key":
                self.headers["api-key"] = key
            else:
                self.headers["Authorization"] = f"Bearer {key}"
        self.json_mode = str(json_mode).lower()
        self.timeout = timeout
        self._no_response_format = self.json_mode == "off"
        self._use_max_completion = False
        self._no_temperature = False

    def _payload(self, req: LLMRequest) -> dict[str, Any]:
        p: dict[str, Any] = {"model": req.model, "messages": req.messages}
        if not self._no_temperature:
            p["temperature"] = req.temperature
        p["max_completion_tokens" if self._use_max_completion else "max_tokens"] = req.max_output_tokens
        if req.json_mode and not self._no_response_format:
            p["response_format"] = {"type": "json_object"}
        return p

    def _adapt(self, err: LLMError) -> bool:
        """Turn one known incompatibility off. Returns True if a retry makes sense."""
        body = (err.body or str(err)).lower()
        if err.status not in (400, 422):
            return False
        if "max_tokens" in body and not self._use_max_completion:
            self._use_max_completion = True
            return True
        if "temperature" in body and not self._no_temperature:
            self._no_temperature = True
            return True
        if ("response_format" in body or "json_object" in body or "json mode" in body) \
                and not self._no_response_format and self.json_mode != "on":
            self._no_response_format = True
            return True
        return False

    def complete(self, req: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        for _ in range(4):
            try:
                data = _post_json(f"{self.base_url}/chat/completions", self._payload(req), self.headers, self.timeout)
                break
            except LLMError as e:
                if not self._adapt(e):
                    raise
        else:
            raise LLMError(f"{self.name}: request kept failing after adapting parameters")
        latency = (time.perf_counter() - t0) * 1000
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{self.name}: unexpected response {json.dumps(data)[:400]}")
        text = msg.get("content") or ""
        usage = data.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0
        return LLMResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(json.dumps(req.messages))),
            output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            cached_input_tokens=int(cached),
            latency_ms=latency,
            truncated=choice.get("finish_reason") == "length",
        )

    def list_models(self) -> list[str]:
        req = urllib.request.Request(f"{self.base_url}/models", headers=self.headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
        return [m.get("id", "") for m in data.get("data", [])]


class GeminiProvider:
    """Gemini API (AI Studio key). Implicit context caching is automatic on recent
    models when the prompt starts with a long, stable prefix; usageMetadata then
    reports cachedContentTokenCount, which we bill at the cached price."""

    def __init__(self, name: str, api_key_env: str = "GEMINI_API_KEY",
                 base_url: str = "https://generativelanguage.googleapis.com/v1beta", **_: Any):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise LLMError(f"Provider '{name}' needs the environment variable {api_key_env}")

    def complete(self, req: LLMRequest) -> LLMResponse:
        system = "\n\n".join(m["content"] for m in req.messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in req.messages if m["role"] != "system"
        ]
        gen_cfg: dict[str, Any] = {"temperature": req.temperature, "maxOutputTokens": req.max_output_tokens}
        if req.json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"{self.base_url}/models/{req.model}:generateContent"
        t0 = time.perf_counter()
        data = _post_json(url, payload, {"x-goog-api-key": self.api_key})
        latency = (time.perf_counter() - t0) * 1000
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        except (KeyError, IndexError):
            raise LLMError(f"Gemini returned no content: {json.dumps(data)[:400]}")
        u = data.get("usageMetadata") or {}
        output = int(u.get("candidatesTokenCount") or 0) + int(u.get("thoughtsTokenCount") or 0)
        return LLMResponse(
            text=text,
            input_tokens=int(u.get("promptTokenCount") or estimate_tokens(json.dumps(req.messages))),
            output_tokens=output or estimate_tokens(text),
            cached_input_tokens=int(u.get("cachedContentTokenCount") or 0),
            latency_ms=latency,
            truncated=data["candidates"][0].get("finishReason") == "MAX_TOKENS",
        )


def build_provider(name: str, cfg: dict[str, Any]):
    kind = cfg.get("type")
    args = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "ollama":
        return OllamaProvider(name, **args)
    if kind == "openai_compat":
        return OpenAICompatProvider(name, **args)
    if kind == "gemini":
        return GeminiProvider(name, **args)
    if kind == "fake":
        from .fake import SimProvider
        return SimProvider(name, **args)
    raise LLMError(f"Unknown provider type '{kind}' for provider '{name}'")
