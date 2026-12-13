"""Real provider adapters, exercised against a local mock HTTP server (no network, no keys)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from storebrief.llm.base import LLMRequest
from storebrief.llm.providers import GeminiProvider, OllamaProvider, OpenAICompatProvider

SEEN: list = []
FLAKY = {"left": 0}   # how many 429s /v1/chat/completions still has to answer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, dict(self.headers), body))
        if self.path == "/api/chat":
            out = {"message": {"content": '{"final": {"ok": true}}'}, "prompt_eval_count": 120, "eval_count": 9}
        elif self.path == "/v1/chat/completions" and FLAKY["left"] > 0:
            FLAKY["left"] -= 1
            self.send_response(429); self.send_header("Retry-After", "0"); self.send_header("Content-Length", "0")
            self.end_headers(); return
        elif self.path == "/v1/chat/completions":
            out = {"choices": [{"message": {"content": '{"final": {}}'}, "finish_reason": "length"}],
                   "usage": {"prompt_tokens": 2000, "completion_tokens": 50, "prompt_tokens_details": {"cached_tokens": 1024}}}
        elif ":generateContent" in self.path:
            out = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": '{"final": 1}'}]}}],
                   "usageMetadata": {"promptTokenCount": 3000, "candidatesTokenCount": 40, "thoughtsTokenCount": 60,
                                     "cachedContentTokenCount": 2048}}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


REQ = LLMRequest(messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], model="m")


def test_ollama(server):
    r = OllamaProvider("o", base_url=server).complete(REQ)
    path, _, body = SEEN[-1]
    assert body["format"] == "json" and body["think"] is False and body["options"]["temperature"] == 0
    assert r.input_tokens == 120 and r.output_tokens == 9 and "final" in r.text


def test_openai_compat_reports_cached_tokens(server, monkeypatch):
    monkeypatch.setenv("K", "secret")
    r = OpenAICompatProvider("x", base_url=server + "/v1", api_key_env="K").complete(REQ)
    _, headers, body = SEEN[-1]
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer secret" and body["response_format"] == {"type": "json_object"}
    assert (r.input_tokens, r.cached_input_tokens, r.output_tokens) == (2000, 1024, 50)
    assert r.truncated                                        # finish_reason "length" is not lost


def test_rate_limit_is_retried_after_the_wait_the_server_asks_for(server):
    FLAKY["left"] = 2
    n = len(SEEN)
    r = OpenAICompatProvider("x", base_url=server + "/v1").complete(REQ)
    assert r.output_tokens == 50 and len(SEEN) == n + 3       # two 429s, then the answer


def test_gemini_maps_system_drops_thoughts_and_bills_them(server, monkeypatch):
    monkeypatch.setenv("G", "k")
    r = GeminiProvider("g", api_key_env="G", base_url=server).complete(REQ)
    path, headers, body = SEEN[-1]
    assert path == "/models/m:generateContent" and {k.lower(): v for k, v in headers.items()}["x-goog-api-key"] == "k"
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "hi"}]}]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert r.text == '{"final": 1}'
    assert (r.input_tokens, r.cached_input_tokens, r.output_tokens) == (3000, 2048, 100)
