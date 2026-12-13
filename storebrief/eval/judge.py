"""LLM-as-judge.

Two modes:
- rubric:   1-5 scores on five dimensions with written anchors, judged against
            the FACTS (fetched by code), not against the agents' own findings,
            so the judge can catch what the agents missed.
- pairwise: A vs B on the same store-day, run twice with the order swapped.
            A verdict only counts when both orders agree; otherwise it is a tie
            and the pair is logged as position-inconsistent. The consistency
            rate is itself reported: a judge that flips with the order is
            measuring position, not quality.

Good practice wired in: temperature 0, judge model from the 'judge' tier
(ideally another model family than the one being judged), cached verdicts
(the same brief is never paid for twice), and calibration against the
deterministic ground truth (and human labels, when you have them).
"""
from __future__ import annotations

from typing import Any

from ..llm.base import LLMError
from ..llm.client import CostTracker, LLMClient
from ..llm.jsonutil import parse_json
from ..tools.registry import compact

DIMENSIONS = ("faithfulness", "coverage", "actionability", "prioritization", "concision")

RUBRIC_SYSTEM = """\
You are a senior retail operations reviewer grading a store manager's AI-generated morning brief.
Grade ONLY against the FACTS provided (yesterday's sales vs forecast, low stock and what nearby stores could
transfer, promotions, today's staffing, weather and events). Quantities derived from the facts (e.g. a
transfer no larger than transferable_units, or missing hours = required - planned) are supported. Be strict and consistent; length is not quality.

## What counts as significant in the facts
- stockout: closing_stock 0 on a SKU (the most urgent: sales are being lost now)
- demand_spike: sales >= 2x forecast and >= 8 units above it
- promo_underperform: realised_uplift < 1.2
- staff_shortage: staffing gap_pct <= -15
- weather_shift: today <= 2C after a drop of >= 5C, or rain >= 15 mm
- local_event: a high-impact event today or tomorrow

## Dimensions (integer 1-5)
- faithfulness: 5 = every number and claim is supported by the facts; 3 = one unsupported number or claim;
  1 = several invented numbers or claims that contradict the facts.
- coverage: 5 = every significant fact is addressed; 3 = about half are; 1 = most are missed.
- actionability: 5 = every action says who does what, how much, today; 3 = some actions are vague
  ("monitor", "check"); 1 = nothing executable.
- prioritization: 5 = the most costly problem is first; 3 = it is present but buried; 1 = it is missing.
- concision: 5 = 3-5 short actions, no duplicates or filler; 3 = some redundancy; 1 = bloated or repetitive.

## How to respond
Reply with ONE JSON object:
{"rationale": "<2-4 sentences citing specific facts>",
 "scores": {"faithfulness": n, "coverage": n, "actionability": n, "prioritization": n, "concision": n}}
Write the rationale first, then the scores.
"""

PAIRWISE_SYSTEM = """\
You are a senior retail operations reviewer. Two AI-generated morning briefs (A and B) were written for the
same store and day from the same FACTS. Decide which one a store manager should receive.

Judge on, in this order: (1) faithfulness to the facts (invented numbers are disqualifying),
(2) coverage of the significant problems (stock-outs, demand spikes, failing promotions, understaffing,
weather shifts, high-impact local events), (3) prioritization, (4) actionability.
Ignore the order in which the briefs are shown and ignore their length.

## How to respond
Reply with ONE JSON object: {"reason": "<2-3 sentences>", "winner": "A" | "B" | "tie"}
"""


class Judge:
    def __init__(self, client: LLMClient, model_alias: str):
        self.client = client
        self.model = model_alias
        self.tracker = CostTracker()

    def _ask(self, system: str, user: str, meta: dict[str, Any]) -> dict[str, Any] | None:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for attempt in range(2):
            try:
                res = self.client.chat(msgs, role="judge", model_alias=self.model, tracker=self.tracker,
                                       meta={"task": meta, "attempt": attempt}, max_output_tokens=800)
            except LLMError:   # "not judged" for this brief; one failed call must not lose the whole run
                return None
            try:
                obj = parse_json(res.text)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
            res.record.ok = False
            msgs = msgs[:2] + [{"role": "assistant", "content": res.text[:1500]},
                               {"role": "user", "content": "That was not valid JSON. Reply again with the JSON object only."}]
        return None

    def rubric(self, facts: dict[str, Any], brief: dict[str, Any] | None) -> dict[str, Any] | None:
        if not brief:
            return {d: 1 for d in DIMENSIONS} | {"overall": 1.0, "rationale": "no brief"}
        user = f"FACTS:\n{compact(facts)}\n\nBRIEF:\n{compact(brief)}"
        obj = self._ask(RUBRIC_SYSTEM, user, {"mode": "rubric", "facts": facts, "brief": brief})
        if obj is None:
            return None
        sc = obj.get("scores", obj)
        try:
            scores = {d: int(min(5, max(1, round(float(sc[d]))))) for d in DIMENSIONS}
        except (KeyError, TypeError, ValueError):
            return None
        scores["overall"] = sum(scores[d] for d in DIMENSIONS) / len(DIMENSIONS)
        scores["rationale"] = str(obj.get("rationale", ""))[:600]
        return scores

    def _one_order(self, facts, a, b) -> str | None:
        user = f"FACTS:\n{compact(facts)}\n\nBRIEF A:\n{compact(a)}\n\nBRIEF B:\n{compact(b)}"
        obj = self._ask(PAIRWISE_SYSTEM, user, {"mode": "pairwise", "facts": facts, "brief_a": a, "brief_b": b})
        w = str((obj or {}).get("winner", "")).strip().upper()
        return {"A": "A", "B": "B", "TIE": "tie"}.get(w)

    def pairwise(self, facts: dict[str, Any], x: dict[str, Any] | None, y: dict[str, Any] | None) -> dict[str, Any]:
        """Compare x and y. Returns winner in {'x', 'y', 'tie'} and whether both orders agreed."""
        if not x or not y:
            return {"winner": "y" if not x and y else "x" if x and not y else "tie", "consistent": True, "orders": []}
        first = self._one_order(facts, x, y)        # x shown as A
        second = self._one_order(facts, y, x)       # x shown as B
        v1 = {"A": "x", "B": "y", "tie": "tie"}.get(first or "", None)
        v2 = {"A": "y", "B": "x", "tie": "tie"}.get(second or "", None)
        consistent = v1 is not None and v1 == v2
        return {"winner": v1 if consistent else "tie", "consistent": consistent, "orders": [first, second]}
