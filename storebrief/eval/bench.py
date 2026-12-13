"""Benchmark runner: configs x store-days -> metrics, judge scores, costs, report."""
from __future__ import annotations

import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from ..config import DEFAULT_DB, RUNS_DIR, endpoint_label, load_settings, load_yaml, resolve_profile
from ..llm.client import CachePolicy, LLMClient
from ..runtime import RunConfig, build_runtime
from ..tools.retail import RetailDB
from . import stats
from .judge import DIMENSIONS, Judge
from .metrics import brief_to_text, dumps, score_run

Log = Callable[[str], None]


def _store_days(db: RetailDB, eval_set: dict[str, Any], limit: int | None) -> list[tuple[str, str]]:
    stores = [s["store_id"] for s in db.stores()]
    if eval_set.get("stores") not in (None, "all"):
        stores = [s for s in stores if s in set(eval_set["stores"])]
    pairs = [(s, d) for d in eval_set["dates"] for s in stores]
    return pairs[:limit] if limit else pairs


def run_bench(bench_path: str | Path, *, profile: str | None = None, db_path: str | Path = DEFAULT_DB,
              out_dir: str | Path | None = None, limit: int | None = None, only: list[str] | None = None,
              log: Log = print) -> Path:
    cfg = load_yaml(bench_path)
    settings = load_settings()
    profile = resolve_profile(profile or cfg.get("profile", "auto"))
    prof = settings.profile(profile)
    run_dir = Path(out_dir or RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    db = RetailDB(db_path)
    pairs = _store_days(db, cfg["eval_set"], limit)
    configs = [RunConfig.from_dict(c) for c in cfg["configs"]]
    if only:
        configs = [c for c in configs if c.name in only or c.name == cfg.get("baseline")]
    workers = int(cfg.get("workers", 4))
    models = {t: settings.model(getattr(prof, t)).model for t in ("small", "large", "judge")}
    where = f" @ {endpoint_label()}" if profile == "openai" else ""
    log(f"profile={profile}{where} ({models['small']} / {models['large']}, judge {models['judge']}) | {len(configs)} configs x "
        f"{len(pairs)} store-days -> {run_dir}")

    # ------------------------------------------------------------ 1. run configs
    runs: dict[str, list[dict[str, Any]]] = {}
    tool_stats: dict[str, dict[str, int]] = {}
    ledger_rows: list[dict[str, Any]] = []
    for c in configs:
        rt = build_runtime(profile, c, cache_dir=run_dir / "cache" / _safe(c.name), db_path=db_path, settings=settings)

        def one(pair, rt=rt):
            s, d = pair
            try:
                r = rt.pipeline.run(s, d)
            except Exception as e:  # keep the benchmark going; count it as a failed brief
                return {"store_id": s, "brief_date": d, "brief": None, "error": f"{type(e).__name__}: {e}",
                        "cost": {"cost_usd": 0.0, "saved_usd": 0.0, "calls": 0, "cache_hits": 0, "input_tokens": 0,
                                 "cached_input_tokens": 0, "output_tokens": 0, "escalations": 0, "invalid_outputs": 0,
                                 "cost_by_role": {}, "events": []},
                        "latency_ms": 0.0, "_facts": {}, "_evidence": [], "_ledger": []}
            d_ = r.to_dict()
            d_["_facts"], d_["_evidence"], d_["_ledger"] = r.facts, r.evidence, r.ledger
            return d_

        passes = [(c.name, None)]
        if c.cache and cfg.get("rerun_cached", False):
            passes.append((f"{c.name} (rerun)", None))   # same runtime, warm caches
        for label, _ in passes:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(one, pairs))
            _finish(label, results, db, runs, tool_stats, ledger_rows, rt, log, t0)
        rt.close()

    # ------------------------------------------------------------- 2. judge
    judge_cfg = cfg.get("judge", {})
    jclient = LLMClient(settings, prof, cache_dir=run_dir / "cache" / "judge", policy=CachePolicy(llm=True))
    judge = Judge(jclient, prof.judge)
    if judge_cfg.get("rubric", True):
        log(f"judging (rubric) with {prof.judge} ...")
        jobs = [(name, r) for name, rs in runs.items() for r in rs]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(lambda job: judge.rubric(job[1]["_facts"], job[1]["brief"]), jobs))
        for (name, r), sc in zip(jobs, scores):
            r["judge"] = sc
    baseline = cfg.get("baseline", configs[0].name)
    pairwise: dict[str, list[dict[str, Any]]] = {}
    if judge_cfg.get("pairwise", True) and baseline in runs:
        log(f"judging (pairwise vs {baseline}, both orders) ...")
        base = {(r["store_id"], r["brief_date"]): r for r in runs[baseline]}
        for name, rs in runs.items():
            if name == baseline or name.endswith("(rerun)"):
                continue
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pairwise[name] = list(pool.map(
                    lambda r: judge.pairwise(r["_facts"], r["brief"], base[(r["store_id"], r["brief_date"])]["brief"]), rs))
    judge_cost = judge.tracker.summary()
    jclient.close()

    # ------------------------------------------------------------- 3. summarize
    summary = summarize(runs, pairwise, baseline, cfg, judge_cost, tool_stats)
    summary["meta"] = {"profile": profile, "models": models, "endpoint": endpoint_label() if profile == "openai" else None,
                       "bench_file": str(bench_path),
                       "n_store_days": len(pairs), "dates": cfg["eval_set"]["dates"],
                       "created": datetime.now().isoformat(timespec="seconds")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    with open(run_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for name, rs in runs.items():
            for r in rs:
                f.write(dumps({"config": name, **{k: v for k, v in r.items() if not k.startswith("_")}}) + "\n")
    if ledger_rows:
        with open(run_dir / "ledger.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ledger_rows[0]))
            w.writeheader()
            w.writerows(ledger_rows)
    _write_label_sheet(runs, run_dir / "to_label.csv")
    from .report import write_report
    write_report(run_dir, summary, runs)
    log(f"done -> {run_dir / 'report.html'}")
    return run_dir


def _finish(label, results, db, runs, tool_stats, ledger_rows, rt, log, t0) -> None:
    calls0, hits0 = getattr(rt, "_tc", (0, 0))
    for r in results:
        issues = db.issues(r["store_id"], r["brief_date"])
        r["metrics"] = score_run(r, issues, r["_evidence"])
        r["ground_truth"] = [{k: i[k] for k in ("type", "sku", "severity")} for i in issues]
        for row in r.pop("_ledger"):
            ledger_rows.append({"config": label, "store_id": r["store_id"], "brief_date": r["brief_date"], **row})
    tool_stats[label] = {"tool_calls": rt.tools.calls - calls0, "tool_cache_hits": rt.tools.cache_hits - hits0}
    rt._tc = (rt.tools.calls, rt.tools.cache_hits)
    runs[label] = results
    cost = sum(r["cost"]["cost_usd"] for r in results)
    rec = stats.mean([r["metrics"]["recall"] for r in results])
    log(f"  {label:<30} recall {rec:.2f}  cost ${cost:.4f}  ({time.perf_counter() - t0:.1f}s)")


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)


def summarize(runs, pairwise, baseline, cfg, judge_cost, tool_stats) -> dict[str, Any]:
    proj = cfg.get("projection", {"stores": 1000, "days_per_month": 30})
    per_month = proj["stores"] * proj["days_per_month"]
    out: dict[str, Any] = {"configs": {}, "baseline": baseline, "judge_cost": judge_cost, "projection": proj}
    base_rs = runs.get(baseline, [])
    for name, rs in runs.items():
        m = lambda k: [r["metrics"][k] for r in rs]
        cost = [r["cost"]["cost_usd"] for r in rs]
        saved = [r["cost"]["saved_usd"] for r in rs]
        lat = [r["latency_ms"] for r in rs]
        judged = [r.get("judge") for r in rs]
        overall = [j["overall"] for j in judged if j]
        calls = sum(r["cost"]["calls"] for r in rs)
        hits = sum(r["cost"]["cache_hits"] for r in rs)
        by_role: dict[str, float] = {}
        for r in rs:
            for k, v in r["cost"].get("cost_by_role", {}).items():
                by_role[k] = by_role.get(k, 0) + v
        tools = tool_stats[name]
        s = {
            "n": len(rs),
            "valid_rate": stats.mean(m("valid")),
            "recall": stats.mean(m("recall")), "recall_ci": stats.bootstrap_ci(m("recall")),
            "precision": stats.mean(m("precision")),
            "top_priority_hit": stats.mean(m("top_priority_hit")),
            "numeric_faithfulness": stats.mean(m("numeric_faithfulness")),
            "judge_overall": stats.mean(overall) if overall else None,
            "judge_overall_ci": stats.bootstrap_ci(overall) if overall else None,
            "judge_dims": {d: stats.mean([j[d] for j in judged if j]) for d in DIMENSIONS} if overall else {},
            "cost_per_brief": stats.mean(cost), "cost_total": sum(cost),
            "saved_total": sum(saved), "cost_without_cache": sum(cost) + sum(saved),
            "cost_month_projection": stats.mean(cost) * per_month,
            "llm_calls_per_brief": calls / len(rs) if rs else 0,
            "llm_cache_hit_rate": hits / calls if calls else 0.0,
            "tool_cache_hit_rate": tools["tool_cache_hits"] / tools["tool_calls"] if tools["tool_calls"] else 0.0,
            "input_tokens": sum(r["cost"]["input_tokens"] for r in rs),
            "cached_input_tokens": sum(r["cost"]["cached_input_tokens"] for r in rs),
            "output_tokens": sum(r["cost"]["output_tokens"] for r in rs),
            "escalations": sum(r["cost"]["escalations"] for r in rs),
            "invalid_outputs": sum(r["cost"]["invalid_outputs"] for r in rs),
            "budget_events": sum(sum(e.startswith("budget") for e in r["cost"]["events"]) for r in rs),
            "latency_p50_ms": stats.percentile(lat, 50), "latency_p95_ms": stats.percentile(lat, 95),
            "cost_by_role": by_role,
        }
        if name != baseline and base_rs:
            key = lambda r: (r["store_id"], r["brief_date"])
            b = {key(r): r for r in base_rs}
            s["vs_baseline"] = {
                "recall": stats.paired_test(m("recall"), [b[key(r)]["metrics"]["recall"] for r in rs]),
                "cost_ratio": (stats.mean(cost) / stats.mean([r["cost"]["cost_usd"] for r in base_rs]))
                if stats.mean([r["cost"]["cost_usd"] for r in base_rs]) else None,
            }
            pairs = [(r["judge"]["overall"], b[key(r)]["judge"]["overall"]) for r in rs
                     if r.get("judge") and b[key(r)].get("judge")]          # only briefs judged on both sides
            if len(pairs) >= 2:
                s["vs_baseline"]["judge_overall"] = stats.paired_test([p[0] for p in pairs], [p[1] for p in pairs])
            pw = pairwise.get(name)
            if pw:
                n = len(pw)
                s["pairwise"] = {"win": sum(p["winner"] == "x" for p in pw) / n,
                                 "tie": sum(p["winner"] == "tie" for p in pw) / n,
                                 "loss": sum(p["winner"] == "y" for p in pw) / n,
                                 "position_consistency": sum(p["consistent"] for p in pw) / n}
        out["configs"][name] = s
    pts = [(n, s["cost_per_brief"], s["judge_overall"] if s["judge_overall"] is not None else s["recall"])
           for n, s in out["configs"].items() if not n.endswith("(rerun)")]   # warm reruns are not a design choice
    out["pareto"] = stats.pareto_front(pts)
    # judge calibration against ground truth
    jc, gt, jf, nf = [], [], [], []
    for name, rs in runs.items():
        if name.endswith("(rerun)"):   # same briefs replayed from cache: counting them twice pads the numbers
            continue
        for r in rs:
            if r.get("judge"):
                jc.append(r["judge"]["coverage"]); gt.append(r["metrics"]["recall"])
                jf.append(r["judge"]["faithfulness"]); nf.append(r["metrics"]["numeric_faithfulness"])
    cons = [p["consistent"] for pw in pairwise.values() for p in pw]
    out["judge_calibration"] = {
        "spearman_coverage_vs_recall": stats.spearman(jc, gt),
        "spearman_faithfulness_vs_numeric": stats.spearman(jf, nf),
        "pairwise_position_consistency": stats.mean(cons) if cons else None,
        "n": len(jc),
    }
    return out


def _write_label_sheet(runs, path: Path) -> None:
    """A CSV for human grading (1-5). Feed it back with `storebrief calibrate` to measure
    how far the LLM judge agrees with people."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "store_id", "brief_date", "brief", "human_overall_1to5"])
        for name, rs in runs.items():
            if name.endswith("(rerun)"):   # same briefs again: nobody should grade them twice
                continue
            for r in rs:
                w.writerow([name, r["store_id"], r["brief_date"], brief_to_text(r["brief"]), ""])


def calibrate(run_dir: str | Path, labels_csv: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    judged = {}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("judge"):
            judged[(r["config"], r["store_id"], r["brief_date"])] = r["judge"]["overall"]
    h, j = [], []
    with open(labels_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = (row.get("human_overall_1to5") or "").strip()
            k = (row["config"], row["store_id"], row["brief_date"])
            if v in ("1", "2", "3", "4", "5") and k in judged:   # anything else would crash or corrupt kappa
                h.append(int(v)); j.append(judged[k])
    return {"n": len(h), "spearman": stats.spearman(j, h),
            "weighted_kappa": stats.weighted_kappa([round(x) for x in j], h),
            "mean_abs_error": stats.mean([abs(a - b) for a, b in zip(j, h)]) if h else None}
