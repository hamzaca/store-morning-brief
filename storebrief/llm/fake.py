"""Offline simulator provider ("sim").

It lets the whole system run with no API key and no GPU: agents loop, tools are
called, caches hit, costs are billed, the judge scores, the report renders.

It is NOT a language model. It follows each agent's written rules with a
deterministic, seeded error model:
- `quality` (from models.yaml) sets how often it misses or mislabels a finding,
  hallucinates a number, or returns broken JSON; harder roles fail more often;
- it emulates provider prefix caching: the longest message-aligned prefix the
  model has already seen (if >= `min_prefix_tokens`) is billed as cached input;
- it reports simulated latency (no sleeping) so latency charts have a shape.

Use it to test plumbing, cost mechanics and the benchmark itself. Use real
models (profiles `local`, `gemini`, `hybrid`) for any claim about quality.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from typing import Any

from .base import LLMRequest, LLMResponse, estimate_tokens

# how hard each role is relative to the model's base error rate
DIFFICULTY = {"staffing": 0.15, "inventory": 0.35, "context": 0.3, "sales": 0.6,
              "investigator": 1.0, "writer": 0.9, "critic": 0.8, "judge": 0.5}
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _u(*keys: Any) -> float:
    h = hashlib.blake2b("|".join(map(str, keys)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2 ** 64


class SimProvider:
    def __init__(self, name: str, min_prefix_tokens: int = 1024, **_: Any):
        self.name = name
        self.min_prefix_tokens = min_prefix_tokens
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ API
    def complete(self, req: LLMRequest) -> LLMResponse:
        meta = req.meta
        role = meta.get("role", "?")
        q = float(meta.get("quality", 0.9))
        eq = 1 - (1 - q) * DIFFICULTY.get(role, 0.7)
        msgs = req.messages
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        tool_turns = [json.loads(m["content"].split("\n", 1)[1]) for m in msgs
                      if m["role"] == "user" and m["content"].startswith("TOOL_RESULTS:")]
        results: dict[str, list] = {}
        for turn in tool_turns:
            for o in turn:
                results.setdefault(o["tool"], []).append(o)
        phase = len(tool_turns)
        repairing = "Reply again" in last_user
        forced = "Step budget reached" in last_user
        task_id = hashlib.sha1(json.dumps(meta.get("task", {}), sort_keys=True, default=str).encode()).hexdigest()
        key = (meta.get("alias"), role, task_id, phase)

        if not repairing and _u("json", *key) < (1 - q) * 0.15:
            text = "Sure! Here is the analysis you asked for: {\"thought\": \"checking"   # broken JSON
        else:
            handler = getattr(self, f"_{role}", None)
            if handler is None:
                out = {"thought": "no policy", "final": {}}
            else:
                out = handler(meta.get("task", {}), results, phase, eq, key, forced, meta)
            text = json.dumps(out, ensure_ascii=False)

        # tokens, prefix cache, latency
        per_msg = [estimate_tokens(m["content"]) + 4 for m in msgs]
        in_tokens = sum(per_msg)
        out_tokens = estimate_tokens(text) + 25   # + a little "reasoning" overhead
        cached = self._prefix_cache(req.model, msgs, per_msg)
        large = "large" in req.model
        latency = (550 if large else 220) + out_tokens * (14 if large else 5) + in_tokens * 0.04
        return LLMResponse(text=text, input_tokens=in_tokens, output_tokens=out_tokens,
                           cached_input_tokens=cached, latency_ms=latency)

    def _prefix_cache(self, model: str, msgs: list, per_msg: list[int]) -> int:
        """Emulate implicit prefix caching: the longest message-aligned prefix already
        sent to this model is billed as cached, if it is >= min_prefix_tokens.
        In an agent loop every step re-sends system + task + earlier turns, so from
        step 2 on most of the input is a cacheable prefix."""
        h = hashlib.sha1(model.encode())
        hashes, sizes, total = [], [], 0
        for m, n in zip(msgs, per_msg):
            h.update((m["role"] + "\x00" + m["content"] + "\x01").encode())
            hashes.append(h.hexdigest())
            total += n
            sizes.append(total)
        cached = 0
        with self._lock:
            for k in range(len(msgs) - 1, 0, -1):
                if hashes[k - 1] in self._seen and sizes[k - 1] >= self.min_prefix_tokens:
                    cached = sizes[k - 1]
                    break
            self._seen.update(hashes)
        return cached

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _keep(eq: float, *k: Any) -> bool:
        return _u("keep", *k) < eq

    @staticmethod
    def _result(results: dict, tool: str) -> Any:
        r = results.get(tool)
        return r[-1]["result"] if r else None

    # ---------------------------------------------------------- specialists
    def _sales(self, task, results, phase, eq, key, forced, meta):
        s, d = task["store_id"], task["brief_date"]
        if phase == 0 and not forced:
            return {"thought": "Pull yesterday's deviations and active promos.", "tool_calls": [
                {"name": "sales_vs_forecast", "args": {"store_id": s, "brief_date": d, "top_n": 8}},
                {"name": "get_active_promos", "args": {"store_id": s, "brief_date": d}}]}
        sv = self._result(results, "sales_vs_forecast") or {"largest_deviations": []}
        pr = self._result(results, "get_active_promos") or {"promos": []}
        out = []
        for r in sv["largest_deviations"]:
            if r["ratio"] is None:
                continue
            if r["ratio"] >= 2 and r["delta_units"] >= 8:
                out.append({"type": "demand_spike", "title": f"{r['name']} sold {r['ratio']}x forecast", "sku": r["sku"],
                            "severity": 2, "evidence": {"sales": r["sales"], "forecast": r["forecast"], "ratio": r["ratio"]},
                            "needs_investigation": True})
            elif r["ratio"] <= 0.4 and r["forecast"] >= 4:
                out.append({"type": "demand_drop", "title": f"{r['name']} at {r['ratio']}x forecast", "sku": r["sku"],
                            "severity": 2, "evidence": {"sales": r["sales"], "forecast": r["forecast"], "ratio": r["ratio"]},
                            "needs_investigation": True})
            elif 1.25 <= r["ratio"] < 2 and _u("fp", *key, r["sku"]) < (1 - eq) * 0.5:
                out.append({"type": "demand_spike", "title": f"{r['name']} above forecast", "sku": r["sku"],   # false positive
                            "severity": 1, "evidence": {"sales": r["sales"], "forecast": r["forecast"]}})
        for p in pr["promos"]:
            if p["realised_uplift"] is not None and p["realised_uplift"] < 1.2:
                out.append({"type": "promo_underperform", "title": f"Promo on {p['name']} not working", "sku": p["sku"],
                            "severity": 2, "evidence": {"realised_uplift": p["realised_uplift"],
                                                        "expected_uplift": p["expected_uplift"]}})
        out = [f for f in out if self._keep(eq, *key, f["sku"], f["type"])]
        return {"thought": "Flag what crosses the thresholds.", "final": {"findings": out[:4]}}

    def _inventory(self, task, results, phase, eq, key, forced, meta):
        s, d = task["store_id"], task["brief_date"]
        if phase == 0 and not forced:
            return {"thought": "Find low cover SKUs.", "tool_calls": [
                {"name": "get_stock", "args": {"store_id": s, "brief_date": d, "max_days_cover": 1.5}}]}
        items = (self._result(results, "get_stock") or {"items": []})["items"]
        items = [i for i in items if i["days_of_cover"] < 1.5][:3]
        if phase == 1 and items and not forced:
            return {"thought": "Look for donors.", "tool_calls": [
                {"name": "get_neighbor_stock", "args": {"store_id": s, "sku": i["sku"], "brief_date": d}} for i in items]}
        donors = {o["args"]["sku"]: o["result"] for o in results.get("get_neighbor_stock", [])}
        out = []
        for i in items:
            ev: dict[str, Any] = {"closing_stock": i["closing_stock"], "daily_forecast": i["daily_forecast"],
                                  "days_of_cover": i["days_of_cover"]}
            nb = donors.get(i["sku"], {}).get("neighbors", [])
            best = max(nb, key=lambda n: n["transferable_units"], default=None)
            if best and best["transferable_units"] > 0:
                ev |= {"transfer_from": best["store_id"], "transferable_units": best["transferable_units"]}
            if i["closing_stock"] == 0:
                out.append({"type": "stockout", "title": f"{i['name']} sold out", "sku": i["sku"],
                            "severity": 3 if i["daily_forecast"] >= 5 else 2, "evidence": ev,
                            "needs_investigation": "transfer_from" not in ev})
            else:
                out.append({"type": "low_stock", "title": f"{i['name']} under 1.5 days of cover", "sku": i["sku"],
                            "severity": 2, "evidence": ev, "needs_investigation": True})
        out = [f for f in out if self._keep(eq, *key, f["sku"])]
        return {"thought": "Report empty and nearly empty shelves.", "final": {"findings": out}}

    def _staffing(self, task, results, phase, eq, key, forced, meta):
        if phase == 0 and not forced:
            return {"thought": "Check hours.", "tool_calls": [
                {"name": "get_staffing", "args": {"store_id": task["store_id"], "brief_date": task["brief_date"]}}]}
        st = self._result(results, "get_staffing") or {}
        out = []
        if st.get("gap_pct", 0) <= -15 and self._keep(eq, *key):
            out.append({"type": "staff_shortage", "title": f"Understaffed by {abs(st['gap_pct'])}% today", "sku": None,
                        "severity": 3 if st["gap_pct"] <= -30 else 2,
                        "evidence": {k: st[k] for k in ("required_hours", "planned_hours", "gap_pct")}})
        return {"thought": "Compare planned and required hours.", "final": {"findings": out}}

    def _context(self, task, results, phase, eq, key, forced, meta):
        c = task.get("context", {})
        out = []
        if (c.get("temperature_band") == "<=2C" and c.get("temperature_change") == "drop>=5C") or c.get("rain_band") == "heavy":
            cold = c.get("temperature_band") == "<=2C"
            out.append({"type": "weather_shift", "severity": 2, "sku": None,
                        "title": "Cold snap: winter gear to the entrance" if cold else "Heavy rain: rain jackets forward",
                        "evidence": {"temperature_band": c["temperature_band"], "rain_band": c["rain_band"]}})
        for e in c.get("events", []):
            if e["impact"] == "high":
                out.append({"type": "local_event", "severity": 2, "sku": None,
                            "title": f"High-impact {e['categories'][0]} event {e['when']}",
                            "evidence": {"when": e["when"], "categories": e["categories"]}})
        out = [f for f in out if self._keep(eq, *key, f["title"])]
        return {"thought": "Only what changes today's plan.", "final": {"findings": out}}

    def _investigator(self, task, results, phase, eq, key, forced, meta):
        f = task["finding"]
        s, d, sku = task["store_id"], task["brief_date"], f.get("sku")
        if phase == 0 and sku and not forced:
            return {"thought": "Stock, donors and history for this SKU.", "tool_calls": [
                {"name": "get_stock", "args": {"store_id": s, "brief_date": d, "sku": sku}},
                {"name": "get_neighbor_stock", "args": {"store_id": s, "sku": sku, "brief_date": d}},
                {"name": "get_sku_history", "args": {"store_id": s, "sku": sku, "brief_date": d, "days": 7}}]}
        stock = (self._result(results, "get_stock") or {"items": []})["items"]
        nb = (self._result(results, "get_neighbor_stock") or {"neighbors": []})["neighbors"]
        best = max(nb, key=lambda n: n["transferable_units"], default=None)
        st = stock[0] if stock else {"closing_stock": None, "daily_forecast": 0}
        if not self._keep(eq, *key, "rootcause"):
            return {"thought": "Looks like a demand effect.", "final": {
                "finding": f["title"], "sku": sku, "root_cause": "Probably a temporary change in customer demand.",
                "recommended_action": "Monitor sales over the next days.", "evidence": {}, "confidence": 0.4}}
        units = min(best["transferable_units"], math.ceil(st["daily_forecast"] * 4)) if best else 0
        if st["closing_stock"] == 0:
            cause = f"Shelf empty: closing stock 0 against a daily forecast of {st['daily_forecast']}, so sales were lost."
        else:
            cause = f"Demand above forecast leaves {st['closing_stock']} units, {st.get('days_of_cover')} days of cover."
        action = (f"Transfer {units} units of {sku} from {best['store_id']} today" if units > 0
                  else f"Place an urgent replenishment order for {sku}")
        ev = {"closing_stock": st["closing_stock"], "daily_forecast": st["daily_forecast"]}
        if best:
            ev |= {"transfer_from": best["store_id"], "transferable_units": best["transferable_units"]}
        return {"thought": "Root cause found.", "final": {"finding": f["title"], "sku": sku, "root_cause": cause,
                                                          "recommended_action": action, "evidence": ev, "confidence": 0.85}}

    # ------------------------------------------------------- writer, critic
    def _writer(self, task, results, phase, eq, key, forced, meta):
        findings = task.get("findings", [])
        invs = {i.get("sku"): i for i in task.get("investigations", [])}
        revision = task.get("revision", False)
        groups: dict[Any, list] = {}
        for f in findings:
            groups.setdefault(f.get("sku") or f["type"] + f["title"], []).append(f)
        rank = {"stockout": 0, "staff_shortage": 1, "demand_spike": 2, "promo_underperform": 3, "local_event": 4,
                "weather_shift": 5, "low_stock": 6, "demand_drop": 7, "other": 8}
        actions = []
        for g, fs in groups.items():
            types = {f["type"] for f in fs}
            sku = fs[0].get("sku")
            inv = invs.get(sku) if sku else None
            ev: dict[str, Any] = {}
            for f in fs:
                ev |= f.get("evidence", {})
            if inv:
                ev |= inv.get("evidence", {})
            if "stockout" in types or ("demand_drop" in types and inv and "closing stock 0" in inv["root_cause"]):
                t = "stockout"
            elif "demand_spike" in types and not ("low_stock" in types and len(types) == 1):
                t = "demand_spike"
            elif "low_stock" in types and any(f["type"] == "demand_spike" for f in fs):
                t = "demand_spike"
            else:
                t = sorted(types, key=lambda x: rank.get(x, 9))[0]
            if t == "stockout" and "demand_drop" in types and not revision and not self._keep(eq, *key, g, "label"):
                t = "demand_drop"   # missed that the drop was an empty shelf
            sev = max(f["severity"] for f in fs)
            if inv and re.search(r"\d", inv["recommended_action"]):
                text = inv["recommended_action"]
            elif "transfer_from" in ev:
                text = f"Request {ev['transferable_units']} units of {sku} from {ev['transfer_from']} this morning"
            elif t == "staff_shortage":
                text = f"Call in part-timers to cover {abs(ev.get('required_hours', 0) - ev.get('planned_hours', 0))} missing hours"
            elif t == "promo_underperform":
                text = f"Check shelf price and end-cap placement of {sku} before opening"
            elif inv:
                text = inv["recommended_action"]
            else:
                text = fs[0]["title"]
            nums = {k: v for k, v in ev.items() if isinstance(v, (int, float))}
            why = fs[0]["title"] + (": " + ", ".join(f"{k} {v}" for k, v in list(nums.items())[:3]) if nums else "")
            if not revision and _u("halluc", *key, g) < (1 - eq) * 0.4 and nums:
                k0 = next(iter(nums))
                why += f" (about {round(nums[k0] * 1.7 + 3, 1)} expected)"   # an invented number
            owner = {"stockout": "logistics", "demand_spike": "logistics", "staff_shortage": "store_manager",
                     "promo_underperform": "sport_leader"}.get(t, "sport_leader")
            actions.append({"_sev": sev, "_rank": rank.get(t, 9), "issue_type": t, "sku": sku, "action": text,
                            "why": why, "owner": owner, "evidence": ev})
        actions.sort(key=lambda a: (-a["_sev"], a["_rank"]))
        if not revision:
            actions = [a for a in actions if self._keep(1 - (1 - eq) * 0.5, *key, a["sku"], a["issue_type"], "drop")]
        actions = actions[:5]
        for i, a in enumerate(actions, 1):
            a["priority"] = i
            a.pop("_sev"), a.pop("_rank")
        if not actions:
            actions = [{"priority": 1, "issue_type": "other", "sku": None, "owner": "store_manager",
                        "action": "Run the standard opening checklist", "why": "No issue crossed an alert threshold",
                        "evidence": {}}]
        head = f"{len(actions)} priorities today, starting with {actions[0]['issue_type'].replace('_', ' ')}"
        return {"thought": "Merge and rank.", "final": {"headline": head, "actions": actions}}

    def _critic(self, task, results, phase, eq, key, forced, meta):
        brief = task.get("brief", {})
        acts = brief.get("actions", [])
        inputs = json.dumps({"f": task.get("findings"), "i": task.get("investigations")})
        allowed = {float(n) for n in NUM.findall(inputs)}
        problems = []
        covered = {(a.get("sku"), a.get("issue_type")) for a in acts} | {a.get("sku") for a in acts if a.get("sku")}
        for f in task.get("findings", []):
            if f["severity"] == 3 and (f.get("sku") or (f.get("sku"), f["type"])) not in covered \
                    and (None, f["type"]) not in covered and self._keep(eq, *key, f["title"]):
                problems.append(f"Severity-3 finding not covered: {f['title']}")
        for a in acts:
            bad = [n for n in NUM.findall(a.get("why", "") + " " + a.get("action", "")) if float(n) not in allowed
                   and abs(float(n)) > 10]
            if bad and self._keep(eq, *key, a.get("priority"), "num"):
                problems.append(f"Action {a.get('priority')} quotes numbers not in the inputs: {bad}")
            if not re.search(r"\d", a.get("action", "")) and a.get("issue_type") not in ("weather_shift", "local_event") \
                    and self._keep(eq, *key, a.get("priority"), "vague"):
                problems.append(f"Action {a.get('priority')} is vague: no quantity")
            if a.get("issue_type") == "demand_drop" and a.get("sku") and self._keep(eq, *key, a.get("sku"), "label"):
                problems.append(f"Action {a.get('priority')}: sales drop on {a.get('sku')} - check if it is a stockout")
        return {"thought": "Checked coverage and numbers.", "final": {"ok": not problems, "problems": problems}}

    def _check(self, task, results, phase, eq, key, forced, meta):
        return {"ok": True, "answer": 42}

    # ---------------------------------------------------------------- judge
    def _judge(self, task, results, phase, eq, key, forced, meta):
        if task.get("mode") == "pairwise":
            a, b = task["brief_a"], task["brief_b"]
            sa = _overall(_score(task["facts"], a)) + 0.08 + (_u("na", *key) - 0.5) * 0.3   # mild position bias toward A
            sb = _overall(_score(task["facts"], b)) + (_u("nb", *key) - 0.5) * 0.3
            w = "A" if sa - sb > 0.2 else "B" if sb - sa > 0.2 else "tie"
            return {"winner": w, "reason": "Simulated preference from coverage and faithfulness."}
        sc = _score(task["facts"], task["brief"])
        if _u("jn", *key) > eq:
            dim = sorted(sc)[int(_u("jd", *key) * len(sc))]
            sc[dim] = int(min(5, max(1, sc[dim] + (1 if _u("js", *key) > 0.5 else -1))))
        return {"scores": sc, "rationale": "Simulated rubric scores."}


# -- heuristics shared by the simulated judge -------------------------------------------
def significant_facts(facts: dict) -> list[tuple[str, str | None]]:
    out = []
    low = {i["sku"]: i for i in facts.get("low_stock", [])}
    for r in facts.get("sales_vs_forecast", []):
        if r["ratio"] is not None and r["ratio"] >= 2 and r["delta_units"] >= 8:
            out.append(("demand_spike", r["sku"]))
    for sku, i in low.items():
        if i["closing_stock"] == 0:
            out.append(("stockout", sku))
    for p in facts.get("promos", []):
        if p.get("realised_uplift") is not None and p["realised_uplift"] < 1.2:
            out.append(("promo_underperform", p["sku"]))
    if facts.get("staffing", {}).get("gap_pct", 0) <= -15:
        out.append(("staff_shortage", None))
    w = facts.get("weather", {})
    if w and ((w["today"]["temp_c"] <= 2 and w["temp_change_c"] <= -5) or w["today"]["rain_mm"] >= 15):
        out.append(("weather_shift", None))
    for e in facts.get("events", []):
        if e["impact"] == "high":
            out.append(("local_event", None))
    return out


def _score(facts: dict, brief: dict) -> dict[str, int]:
    acts = brief.get("actions", []) if brief else []
    sig = significant_facts(facts)
    got = 0.0
    for t, sku in sig:
        if any(a["issue_type"] == t and (sku is None or a.get("sku") == sku) for a in acts):
            got += 1
        elif t == "stockout" and any(a.get("sku") == sku for a in acts):
            got += 0.5
    coverage = got / len(sig) if sig else 1.0
    from ..eval.metrics import numeric_faithfulness   # the simulated judge applies the same number rule
    faith = numeric_faithfulness(brief, [facts])["numeric_faithfulness"] if acts else 1.0
    concrete = sum(bool(re.search(r"\d", a.get("action", ""))) for a in acts) / len(acts) if acts else 0
    top_ok = bool(acts) and acts[0]["issue_type"] in ("stockout", "staff_shortage", "demand_spike")
    return {"faithfulness": int(round(1 + 4 * faith)), "coverage": int(round(1 + 4 * coverage)),
            "actionability": int(round(2 + 3 * concrete)), "prioritization": 5 if top_ok else 3,
            "concision": 5 if len(acts) <= 5 else 3}


def _overall(sc: dict[str, int]) -> float:
    return sum(sc.values()) / len(sc)
