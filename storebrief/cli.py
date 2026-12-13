"""Command line.

  storebrief gen-data                         build data/retail.db
  storebrief check --base-url URL --api-key KEY --small-model M [--large-model M] [--judge-model M]
  storebrief brief --store S03 --date 2026-11-25 [--routing tiered] [--trace]
  storebrief bench [--config config/bench.yaml] [--profile gemini] [--limit 12] [--only tiered]
  storebrief calibrate --run runs/<id> --labels runs/<id>/to_label.csv
  storebrief mcp                              serve the retail tools over MCP (stdio)
  storebrief add-user NAME --role admin|manager [--store S03]   web sign-in (asks for the password)
  storebrief serve [--port 8000]              HTTP API (FastAPI) + the web front end (web/), on localhost
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import CONFIG_DIR, DEFAULT_DB, RUNS_DIR


def add_llm_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("OpenAI-compatible endpoint (overrides .env and environment)")
    g.add_argument("--base-url", help="e.g. https://api.openai.com/v1, http://localhost:11434/v1, https://openrouter.ai/api/v1")
    g.add_argument("--api-key", help="API key (prefer LLM_API_KEY in .env: CLI arguments end up in shell history)")
    g.add_argument("--small-model", help="model for the narrow agents")
    g.add_argument("--large-model", help="model for investigator and writer (default: small model)")
    g.add_argument("--judge-model", help="model for the LLM-as-judge (default: large model)")
    g.add_argument("--price-small", metavar="IN/OUT[/CACHED]", help="USD per 1M tokens, e.g. 0.15/0.60/0.075")
    g.add_argument("--price-large", metavar="IN/OUT[/CACHED]")
    g.add_argument("--price-judge", metavar="IN/OUT[/CACHED]")
    g.add_argument("--auth-header", choices=["bearer", "api-key"], help="how the key is sent (api-key for Azure)")
    g.add_argument("--json-mode", choices=["auto", "on", "off"], help="response_format json_object handling")


def apply_llm_args(a: argparse.Namespace) -> None:
    """Map CLI flags onto the LLM_* variables that config/models.yaml reads."""
    import os
    m = {"base_url": "LLM_BASE_URL", "api_key": "LLM_API_KEY", "small_model": "LLM_SMALL_MODEL",
         "large_model": "LLM_LARGE_MODEL", "judge_model": "LLM_JUDGE_MODEL", "auth_header": "LLM_AUTH_HEADER",
         "json_mode": "LLM_JSON_MODE"}
    for attr, env in m.items():
        v = getattr(a, attr, None)
        if v:
            os.environ[env] = v
    for tier in ("small", "large", "judge"):
        v = getattr(a, f"price_{tier}", None)
        if v:
            parts = v.split("/")
            if len(parts) not in (2, 3):
                raise SystemExit(f"--price-{tier} must look like IN/OUT or IN/OUT/CACHED, got {v!r}")
            os.environ[f"LLM_{tier.upper()}_PRICE_IN"] = parts[0]
            os.environ[f"LLM_{tier.upper()}_PRICE_OUT"] = parts[1]
            if len(parts) == 3:
                os.environ[f"LLM_{tier.upper()}_PRICE_CACHED"] = parts[2]
    # with a single model given, large and judge default to it
    small = os.environ.get("LLM_SMALL_MODEL")
    if small:
        os.environ.setdefault("LLM_LARGE_MODEL", small)
        os.environ.setdefault("LLM_JUDGE_MODEL", os.environ["LLM_LARGE_MODEL"])


def _check(a: argparse.Namespace) -> None:
    """One tiny JSON request per tier: is the endpoint reachable, does the key work,
    does the model return parseable JSON, what does a call cost?"""
    import time
    from .config import endpoint_label, load_settings, resolve_profile
    from .llm.client import CostTracker, LLMClient
    from .llm.jsonutil import parse_json
    profile = resolve_profile(a.profile)
    settings = load_settings()
    prof = settings.profile(profile)
    print(f"profile: {profile}" + (f"   endpoint: {endpoint_label()}" if profile == "openai" else ""))
    client = LLMClient(settings, prof)
    ok_all = True
    if profile == "openai":
        try:
            ids = client.provider(settings.model(prof.small)).list_models()
            print(f"  /models: {len(ids)} available" + (f" (e.g. {', '.join(ids[:5])})" if ids else ""))
        except Exception as e:  # many servers do not implement /models: not fatal
            print(f"  /models: not available ({type(e).__name__})")
    seen = set()
    for tier in ("small", "large", "judge"):
        alias = getattr(prof, tier)
        spec = settings.model(alias)
        if (spec.provider, spec.model) in seen:
            print(f"  {tier:<5} -> {spec.model} (same as above)")
            continue
        seen.add((spec.provider, spec.model))
        msgs = [{"role": "system", "content": "You are a health check. Reply with one JSON object only."},
                {"role": "user", "content": 'Reply exactly with {"ok": true, "answer": 42}'}]
        t = CostTracker()
        t0 = time.perf_counter()
        try:
            res = client.chat(msgs, role="check", model_alias=alias, tracker=t, max_output_tokens=200,
                              meta={"task": {}}, use_cache=False)
            try:
                obj = parse_json(res.text)
            except ValueError:
                obj = None
            good = isinstance(obj, dict) and obj.get("answer") == 42
            r = t.records[0]
            prov = client.provider(spec)
            adapted = [n for n, on in (("no response_format", getattr(prov, "_no_response_format", False)),
                                       ("max_completion_tokens", getattr(prov, "_use_max_completion", False)),
                                       ("no temperature", getattr(prov, "_no_temperature", False))) if on]
            print(f"  {tier:<5} -> {spec.model:<32} {'OK' if good else 'BAD JSON'}  {time.perf_counter() - t0:.1f}s  "
                  f"{r.input_tokens} in / {r.output_tokens} out  ${r.cost_usd:.6f}"
                  + (f"  [adapted: {', '.join(adapted)}]" if adapted else ""))
            if not good:
                print(f"        reply: {res.text[:200]!r} {r.note}")
                ok_all = False
        except Exception as e:
            ok_all = False
            print(f"  {tier:<5} -> {spec.model:<32} FAILED: {e}")
    print("all good" if ok_all else "some checks failed")
    if not ok_all:
        raise SystemExit(1)


def _brief(a: argparse.Namespace) -> None:
    from .eval.metrics import brief_to_text, score_run
    from .config import endpoint_label, resolve_profile
    from .runtime import RunConfig, build_runtime
    a.profile = resolve_profile(a.profile)
    if a.profile == "openai":
        print(f"endpoint: {endpoint_label()}")
    cfg = RunConfig(routing=a.routing, cache=not a.no_cache, critic=not a.no_critic, budget_usd=a.budget,
                    shared_prefix=a.shared_prefix)
    rt = build_runtime(a.profile, cfg, cache_dir=Path(a.cache_dir), db_path=a.db)
    r = rt.pipeline.run(a.store, a.date)
    print(f"\n=== {a.store} | {a.date} | profile={a.profile} routing={a.routing} ===\n")
    print(brief_to_text(r.brief.model_dump() if r.brief else None))
    if a.trace:
        print("\n--- agents ---")
        for ag in r.agents:
            flag = " (escalated)" if ag["escalated"] else ""
            print(f"[{ag['role']}] {ag['model']}{flag} ok={ag['ok']} {ag['latency_ms']:.0f}ms")
            for s in ag["steps"]:
                if s.get("tool_calls"):
                    print("   -> " + ", ".join(f"{c['name']}({json.dumps(c['args'])})" for c in s["tool_calls"]))
                elif s.get("final"):
                    print(f"   final: {s.get('thought', '')}")
        print("\n--- findings ---")
        for f in r.findings:
            print(f"  {f.severity} {f.type:<20} {f.sku or '-':<8} {f.title}")
    issues = rt.db.issues(a.store, a.date)
    m = score_run(r.to_dict(), issues, r.evidence)
    c = r.cost
    print(f"\n--- score vs ground truth ---\n  recall {m['recall']:.0%}  precision {m['precision']:.0%}  "
          f"numbers verified {m['numeric_faithfulness']:.0%}  missed {m['missed'] or 'none'}")
    print(f"--- cost ---\n  ${c['cost_usd']:.5f}  ({c['calls']} LLM calls, {c['cache_hits']} cache hits, "
          f"saved ${c['saved_usd']:.5f}, {c['input_tokens']} in / {c['cached_input_tokens']} cached / "
          f"{c['output_tokens']} out tokens, ~{r.latency_ms / 1000:.1f}s critical path)")
    for role, v in sorted(c["cost_by_role"].items(), key=lambda x: -x[1]):
        print(f"    {role:<13} ${v:.5f}")
    for e in c["events"]:
        print(f"  ! {e}")
    rt.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="storebrief", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-data", help="generate the synthetic retail database")
    g.add_argument("--db", default=str(DEFAULT_DB))
    g.add_argument("--seed", type=int, default=7)

    b = sub.add_parser("brief", help="run the multi-agent pipeline for one store-day")
    b.add_argument("--store", default="S03")
    b.add_argument("--date", default="2026-11-25")
    b.add_argument("--profile", default="auto", help="auto = 'openai' if an endpoint is configured, else 'offline'")
    b.add_argument("--routing", default="tiered", choices=["all_small", "all_large", "tiered", "cascade"])
    b.add_argument("--no-cache", action="store_true")
    b.add_argument("--no-critic", action="store_true")
    b.add_argument("--budget", type=float, default=None, help="USD budget per brief")
    b.add_argument("--shared-prefix", action="store_true",
                   help="start every agent's prompt with the same block so the provider can cache it (longer prompts)")
    b.add_argument("--trace", action="store_true", help="print every agent step and tool call")
    b.add_argument("--db", default=str(DEFAULT_DB))
    b.add_argument("--cache-dir", default=str(RUNS_DIR / "_cli_cache"))
    add_llm_args(b)

    k = sub.add_parser("bench", help="run the benchmark matrix and write an HTML report")
    k.add_argument("--config", default=str(CONFIG_DIR / "bench.yaml"))
    k.add_argument("--profile", default=None, help="override the profile in the bench file")
    k.add_argument("--limit", type=int, default=None, help="only the first N store-days")
    k.add_argument("--only", nargs="*", default=None, help="only these config names (+ baseline)")
    k.add_argument("--out", default=None)
    k.add_argument("--db", default=str(DEFAULT_DB))
    add_llm_args(k)

    h = sub.add_parser("check", help="test the LLM endpoint (one tiny JSON call per tier)")
    h.add_argument("--profile", default="auto")
    add_llm_args(h)

    c = sub.add_parser("calibrate", help="agreement between the LLM judge and human grades")
    c.add_argument("--run", required=True)
    c.add_argument("--labels", required=True)

    m = sub.add_parser("mcp", help="serve the retail tools over MCP (stdio)")
    m.add_argument("--db", default=str(DEFAULT_DB))

    w = sub.add_parser("serve", help="HTTP API and web front end on localhost")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--profile", default="auto", help="auto = 'openai' if an endpoint is configured, else 'offline'")
    w.add_argument("--db", default=str(DEFAULT_DB))
    add_llm_args(w)

    u = sub.add_parser("add-user", help="create a web user, or reset their password, role and store")
    u.add_argument("username")
    u.add_argument("--role", required=True, choices=["admin", "manager"])
    u.add_argument("--store", default=None, help="the manager's store, e.g. S03")
    u.add_argument("--password", default=None, help="asked for when omitted (CLI arguments end up in shell history)")
    u.add_argument("--db", default=str(DEFAULT_DB))

    for stream in (sys.stdout, sys.stderr):      # Windows consoles default to cp1252
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    a = p.parse_args(argv)
    from .config import load_dotenv
    load_dotenv()
    apply_llm_args(a)
    if a.cmd == "gen-data":
        from .data.generate import generate
        print(json.dumps(generate(a.db, seed=a.seed), indent=2))
    elif a.cmd == "brief":
        _brief(a)
    elif a.cmd == "check":
        _check(a)
    elif a.cmd == "bench":
        from .eval.bench import run_bench
        run_bench(a.config, profile=a.profile, db_path=a.db, out_dir=a.out, limit=a.limit, only=a.only)
    elif a.cmd == "calibrate":
        from .eval.bench import calibrate
        print(json.dumps(calibrate(a.run, a.labels), indent=2))
    elif a.cmd == "mcp":
        from .tools.mcp_server import main as serve
        serve(a.db)
    elif a.cmd == "serve":
        from .config import resolve_profile
        try:
            from .server import serve
        except ImportError as e:
            raise SystemExit(f'{e}. The web server needs: pip install -e ".[web]"')
        serve(a.db, resolve_profile(a.profile), a.port)
    elif a.cmd == "add-user":
        import getpass
        from .appdb import APP_DB, AppDB
        from .tools.retail import RetailDB
        if a.store and a.store not in {s["store_id"] for s in RetailDB(a.db).stores()}:
            raise SystemExit(f"unknown store {a.store}")
        try:
            AppDB(APP_DB).add_user(a.username, a.password or getpass.getpass("Password: "), a.role, a.store)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"user {a.username} ({a.role}{', ' + a.store if a.store else ''}) saved")


if __name__ == "__main__":
    main(sys.argv[1:])
