"""End to end over HTTP: the whole multi-agent pipeline and `storebrief check`,
pointed at a mock OpenAI-compatible server with a base URL and an API key."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from storebrief.cli import main
from storebrief.config import load_settings
from storebrief.llm.base import LLMRequest
from storebrief.llm.providers import OpenAICompatProvider
from storebrief.runtime import RunConfig, build_runtime

KEY = "sk-test-123"
CALLS: list = []
STRICT = {"on": False}   # emulate a reasoning-model server: rejects max_tokens, temperature and json_object


def reply_for(messages):
    system = messages[0]["content"]
    if "BRIEF WRITER" in system:
        return {"thought": "ok", "final": {"headline": "1 priority", "actions": [
            {"priority": 1, "issue_type": "staff_shortage", "sku": None, "action": "Call in 2 part-timers",
             "why": "planned below required", "owner": "store_manager", "evidence": {}}]}}
    if "CRITIC" in system:
        return {"thought": "fine", "final": {"ok": True, "problems": []}}
    if "health check" in system:
        return {"ok": True, "answer": 42}
    return {"thought": "nothing", "final": {"findings": []}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"data": [{"id": "mock-small"}, {"id": "mock-large"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = {k.lower(): v for k, v in self.headers.items()}.get("authorization")
        CALLS.append({"path": self.path, "auth": auth, "body": body})
        if auth != f"Bearer {KEY}":
            return self._send(401, {"error": {"message": "invalid api key"}})
        if STRICT["on"]:
            for bad in ("max_tokens", "temperature", "response_format"):
                if bad in body:
                    return self._send(400, {"error": {"message": f"Unsupported parameter: '{bad}'"}})
        if self.path.endswith("/embeddings"):
            return self._send(200, {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})
        text = json.dumps(reply_for(body["messages"]))
        self._send(200, {"choices": [{"message": {"content": text}}],
                         "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                                   "prompt_tokens_details": {"cached_tokens": 200}}})


@pytest.fixture
def endpoint(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for k in list(os.environ):
        if k.startswith("LLM_"):
            monkeypatch.delenv(k)
    CALLS.clear()
    STRICT["on"] = False
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()
    for k in list(os.environ):          # the CLI writes LLM_* directly: clean up after it
        if k.startswith("LLM_"):
            del os.environ[k]


def test_pipeline_runs_against_an_openai_compatible_url(endpoint, monkeypatch, db_path, tmp_path):
    monkeypatch.setenv("LLM_BASE_URL", endpoint)
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setenv("LLM_SMALL_MODEL", "mock-small")
    monkeypatch.setenv("LLM_LARGE_MODEL", "mock-large")
    monkeypatch.setenv("LLM_SMALL_PRICE_IN", "1")
    monkeypatch.setenv("LLM_SMALL_PRICE_OUT", "2")
    monkeypatch.setenv("LLM_SMALL_PRICE_CACHED", "0.1")
    rt = build_runtime("openai", RunConfig(routing="tiered", cache=False), db_path=db_path, settings=load_settings())
    run = rt.pipeline.run("S03", "2026-11-25")
    assert run.brief is not None and run.brief.actions[0].issue_type == "staff_shortage"
    models = {c["body"]["model"] for c in CALLS}
    assert models == {"mock-small", "mock-large"}                       # tiered routing over HTTP
    assert all(c["auth"] == f"Bearer {KEY}" for c in CALLS)
    small = [r for r in run.ledger if r["model"] == "llm-small"][0]
    assert small["cost_usd"] == pytest.approx((800 * 1 + 200 * 0.1 + 100 * 2) / 1e6)   # cached tokens billed at cached price


def test_adapter_learns_server_quirks(endpoint):
    STRICT["on"] = True
    p = OpenAICompatProvider("x", base_url=endpoint, api_key=KEY)
    r = p.complete(LLMRequest(messages=[{"role": "system", "content": "health check"},
                                        {"role": "user", "content": "go"}], model="m"))
    assert json.loads(r.text)["answer"] == 42
    last = CALLS[-1]["body"]
    assert "max_completion_tokens" in last and "temperature" not in last and "response_format" not in last
    n = len(CALLS)
    p.complete(LLMRequest(messages=[{"role": "system", "content": "health check"}, {"role": "user", "content": "go"}], model="m"))
    assert len(CALLS) == n + 1                                            # remembered: no more failed attempts


def test_cli_check_with_url_and_key(endpoint, capsys):
    main(["check", "--base-url", endpoint, "--api-key", KEY, "--small-model", "mock-small",
          "--embed-model", "emb", "--price-small", "0.15/0.60"])
    out = capsys.readouterr().out
    assert "profile: openai" in out and "/models: 2 available" in out and "OK" in out and "embed" in out
    assert "all good" in out and KEY not in out                           # the key is never printed


def test_cli_check_fails_on_bad_key(endpoint, capsys):
    with pytest.raises(SystemExit):
        main(["check", "--base-url", endpoint, "--api-key", "wrong", "--small-model", "mock-small"])
    assert "FAILED" in capsys.readouterr().out
