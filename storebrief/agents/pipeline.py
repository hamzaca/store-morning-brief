"""The multi-agent morning brief.

                         +-> SALES ANALYST  (tools) --+
   store, brief_date ----+-> INVENTORY      (tools) --+--> findings --> INVESTIGATOR x N (tools, parallel)
     (code: store info,  +-> STAFFING       (tools) --+                       |
      weather, events)   +-> LOCAL CONTEXT  (no tools, bucketed input)        v
                                                              BRIEF WRITER --> CRITIC --(reject)--> WRITER (revise)

Orchestration is plain code, on purpose: the fan-out is the same every day,
so paying a model to decide it would add cost and variance for no gain. The
model-driven decisions are the ones that need judgement: which tools to call
and with which SKUs, what the root cause is, what to tell the manager.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..llm.client import CostTracker, LLMClient, Router
from ..tools.registry import ToolRegistry, compact
from ..tools.retail import RetailDB, RetailTools
from .base import AgentEnv, AgentResult, run_agent
from .schemas import Brief, Critique, Finding, Investigation, SpecialistOutput

SPECIALISTS = ("sales", "inventory", "staffing")


@dataclass
class BriefRun:
    store_id: str
    brief_date: str
    brief: Brief | None
    findings: list[Finding]
    investigations: list[Investigation]
    critiques: list[Critique]
    agents: list[dict[str, Any]]
    cost: dict[str, Any]
    latency_ms: float
    facts: dict[str, Any]
    evidence: list[Any]
    ledger: list[dict[str, Any]]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id, "brief_date": self.brief_date,
            "brief": self.brief.model_dump() if self.brief else None,
            "findings": [f.model_dump() for f in self.findings],
            "investigations": [i.model_dump() for i in self.investigations],
            "critiques": [c.model_dump() for c in self.critiques],
            "agents": self.agents, "cost": self.cost, "latency_ms": self.latency_ms,
            "error": self.error,
        }


def bucket_context(weather: dict[str, Any], events: dict[str, Any], brief_date: str) -> dict[str, Any]:
    """Turn raw weather/events into coarse buckets. Identical buckets -> identical
    prompt -> exact-cache hit, across stores of a city and across cities."""
    t = weather["today"]
    temp, drop, rain = t["temp_c"], -weather["temp_change_c"], t["rain_mm"]
    evs = sorted(
        ({"kind": e["kind"], "impact": e["impact"], "categories": e["categories"],
          "when": "today" if e["date"] == brief_date else "tomorrow"} for e in events.get("events", [])),
        key=lambda e: (e["when"], e["kind"]))
    return {
        "temperature_band": "<=2C" if temp <= 2 else "3-7C" if temp <= 7 else "8-14C" if temp <= 14 else ">=15C",
        "temperature_change": "drop>=5C" if drop >= 5 else "stable",
        "rain_band": "heavy" if rain >= 15 else "rain" if rain >= 3 else "light" if rain > 0 else "dry",
        "events": evs,
    }


def enrich_context_findings(findings: list[Finding], weather: dict, events: dict) -> list[Finding]:
    """The context agent saw only buckets; code attaches the real facts afterwards."""
    evs = list(events.get("events", []))
    out = []
    for f in findings:
        if f.type == "weather_shift":
            t = weather["today"]
            f.evidence = {**f.evidence, "temp_c": t["temp_c"], "rain_mm": t["rain_mm"], "condition": t["condition"],
                          "temp_change_c": weather["temp_change_c"]}
        elif f.type == "local_event":
            match = next((e for e in evs if e["impact"] == "high" and
                          any(c in (f.title + json.dumps(f.evidence)).lower() for c in e["categories"])), None)
            match = match or next((e for e in evs if e["impact"] == "high"), None)
            if match is None:
                continue  # the model reported an event that does not exist: drop it
            evs.remove(match)
            f.title = f"{f.title} ({match['name']}, {match['date']})"
            f.evidence = {**f.evidence, "event": match["name"], "event_date": match["date"],
                          "categories": match["categories"]}
        out.append(f)
    return out


def facts_digest(t: RetailTools, store_id: str, brief_date: str, city: str) -> dict[str, Any]:
    """Everything a human reviewer would look at, fetched by code. Given to the judge."""
    low = t.get_stock(store_id, brief_date, max_days_cover=1.5)["items"]
    return {
        "sales_vs_forecast": t.sales_vs_forecast(store_id, brief_date, 8)["largest_deviations"],
        "low_stock": low,
        "neighbor_stock": {i["sku"]: t.get_neighbor_stock(store_id, i["sku"], brief_date)["neighbors"] for i in low[:4]},
        "promos": t.get_active_promos(store_id, brief_date)["promos"],
        "staffing": t.get_staffing(store_id, brief_date),
        "weather": t.get_weather(city, brief_date),
        "events": t.get_local_events(city, brief_date, 1)["events"],
    }


def _agent_summary(r: AgentResult) -> dict[str, Any]:
    return {"role": r.role, "model": r.model, "ok": r.ok, "escalated": r.escalated,
            "latency_ms": round(r.latency_ms, 1), "steps": r.steps, "error": r.error}


class BriefPipeline:
    def __init__(self, client: LLMClient, router: Router, tools: ToolRegistry, db: RetailDB, *,
                 critic: bool = True, max_investigations: int = 2, budget_usd: float | None = None,
                 shared_prefix: bool = False):
        self.client = client
        self.router = router
        self.tools = tools
        self.db = db
        self.critic = critic
        self.max_investigations = max_investigations
        self.budget_usd = budget_usd
        self.shared_prefix = shared_prefix

    def run(self, store_id: str, brief_date: str, tracker: CostTracker | None = None) -> BriefRun:
        # a caller that passes its own tracker still holds the calls made if the run raises half-way
        tracker = tracker or CostTracker(budget_usd=self.budget_usd)
        evidence: list[Any] = []
        env = AgentEnv(self.client, self.router, tracker, self.tools, evidence, self.shared_prefix)
        raw = self.tools.tools
        store = raw.get_store_info(store_id)
        if "error" in store:
            raise ValueError(store["error"])
        city = store["city"]
        weather = raw.get_weather(city, brief_date)
        if "error" in weather:
            raise ValueError(f"{weather['error']} on {brief_date}: is the date inside the data?")
        events = raw.get_local_events(city, brief_date, 1)
        evidence += [store, weather, events]
        base_task = {"store_id": store_id, "store_name": store["name"], "city": city, "brief_date": brief_date}
        agents: list[AgentResult] = []

        # ---- stage 1: specialists + context, in parallel -------------------------
        def specialist(role: str) -> AgentResult:
            task = (f"Store {store_id} ({store['name']}, {city}). Brief date {brief_date} "
                    f"(tools resolve 'yesterday' themselves). Produce your findings.")
            return run_agent(env, role, task, SpecialistOutput, max_steps=4, meta={"task": base_task})

        def context() -> AgentResult:
            buckets = bucket_context(weather, events, brief_date)
            task = "Today's local context (bucketed):\n" + compact(buckets)
            return run_agent(env, "context", task, SpecialistOutput, max_steps=1, meta={"task": {"context": buckets}})

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(specialist, r) for r in SPECIALISTS] + [pool.submit(context)]
            stage1 = [f.result() for f in futs]
        agents += stage1
        findings: list[Finding] = []
        for r in stage1:
            if r.output is None:
                continue
            fs = list(r.output.findings)
            if r.role == "context":
                fs = enrich_context_findings(fs, weather, events)
            findings += fs
        latency = max(r.latency_ms for r in stage1)

        # ---- stage 2: investigations ------------------------------------------
        n_inv = self.max_investigations
        if tracker.over_budget(0.5):
            n_inv = min(n_inv, 1)
            tracker.event("budget: investigations capped at 1")
        todo, seen = [], set()
        for f in sorted(findings, key=lambda f: -f.severity):
            if f.type in ("staff_shortage", "weather_shift", "local_event"):
                continue
            if (f.needs_investigation or f.severity == 3) and f.sku not in seen:
                todo.append(f)
                seen.add(f.sku)
        todo = todo[:n_inv]
        investigations: list[Investigation] = []
        if todo:
            def investigate(f: Finding) -> AgentResult:
                task = (f"Store {store_id} ({city}), brief date {brief_date}.\nFinding to investigate:\n"
                        + compact(f.model_dump()))
                return run_agent(env, "investigator", task, Investigation, max_steps=4,
                                 meta={"task": {**base_task, "finding": f.model_dump()}})
            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                inv_results = list(pool.map(investigate, todo))
            agents += inv_results
            investigations = [r.output for r in inv_results if r.output is not None]
            latency += max(r.latency_ms for r in inv_results)

        # ---- stage 3: writer + critic loop --------------------------------------
        writer_input = {"store": {k: store[k] for k in ("store_id", "name", "city")}, "brief_date": brief_date,
                        "findings": [f.model_dump() for f in findings],
                        "investigations": [i.model_dump() for i in investigations]}
        wtask = "Inputs:\n" + compact(writer_input)
        wmeta = {"task": {**base_task, **writer_input}}
        w = run_agent(env, "writer", wtask, Brief, max_steps=1, meta=wmeta)
        agents.append(w)
        latency += w.latency_ms
        brief = w.output
        critiques: list[Critique] = []
        if brief is not None and self.critic and not tracker.over_budget(0.9):
            ctask = "Inputs:\n" + compact(writer_input) + "\n\nDraft brief:\n" + compact(brief.model_dump())
            c = run_agent(env, "critic", ctask, Critique, max_steps=1,
                          meta={"task": {**wmeta["task"], "brief": brief.model_dump()}})
            agents.append(c)
            latency += c.latency_ms
            if c.output is not None:
                critiques.append(c.output)
                if not c.output.ok and c.output.problems:
                    prior = [{"role": "assistant", "content": compact({"final": brief.model_dump()})},
                             {"role": "user", "content": "A reviewer rejected this draft. Problems:\n- " +
                              "\n- ".join(c.output.problems) + "\nReply with the corrected brief as \"final\"."}]
                    escalate = self.router.can_escalate and not tracker.over_budget(0.8)
                    if escalate:
                        tracker.event("cascade: writer revision escalated to large after critic rejection")
                    w2 = run_agent(env, "writer", wtask, Brief, max_steps=1, escalated=escalate,
                                   meta={"task": {**wmeta["task"], "revision": True, "problems": c.output.problems}},
                                   prior=prior)
                    agents.append(w2)
                    latency += w2.latency_ms
                    if w2.output is not None:
                        brief = w2.output
        elif brief is not None and self.critic:
            tracker.event("budget: critic skipped")

        return BriefRun(
            store_id=store_id, brief_date=brief_date, brief=brief, findings=findings,
            investigations=investigations, critiques=critiques, agents=[_agent_summary(a) for a in agents],
            cost=tracker.summary(), latency_ms=latency,
            facts=facts_digest(raw, store_id, brief_date, city), evidence=evidence, ledger=tracker.to_rows(),
            error=None if brief is not None else (w.error or "writer failed"),
        )
