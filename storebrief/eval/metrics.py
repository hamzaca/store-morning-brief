"""Deterministic metrics, computed against the ground truth injected in the data.

These are cheap, reproducible and cannot be gamed by eloquent prose, which is
why the benchmark reports them next to the LLM-as-judge scores and uses them to
calibrate the judge.
"""
from __future__ import annotations

import json
import re
from typing import Any

NUM = re.compile(r"-?\d+(?:\.\d+)?")
TIME = re.compile(r"\b\d{1,2}[:h]\d{2}\b")
IDS = re.compile(r"\b[A-Z]{1,3}-?\d{2,3}\b")      # SKU / store ids: not quantities


def match_issues(actions: list[dict[str, Any]], issues: list[dict[str, Any]]) -> dict[str, Any]:
    """An issue is found when an action has the same type (and the same SKU, if the issue has one)."""
    matched, missed, used = [], [], set()
    for iss in issues:
        hit = next((i for i, a in enumerate(actions) if i not in used and a["issue_type"] == iss["type"]
                    and (iss["sku"] is None or a.get("sku") == iss["sku"])), None)
        if hit is None:
            missed.append(iss)
        else:
            used.add(hit)
            matched.append(iss)
    top = max((i["severity"] for i in issues), default=0)
    top_hit = any(a["issue_type"] == i["type"] and (i["sku"] is None or a.get("sku") == i["sku"])
                  for a in actions[:2] for i in issues if i["severity"] == top) if issues else True
    return {
        "recall": len(matched) / len(issues) if issues else 1.0,
        "precision": len(used) / len(actions) if actions else 0.0,
        "top_priority_hit": float(top_hit),
        "missed": [f"{m['type']}:{m['sku'] or '-'}" for m in missed],
    }


def _walk_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, dict):
        level = [float(v) for v in obj.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        out.update(level)
        out.update(abs(a - b) for i, a in enumerate(level) for b in level[i + 1:])   # simple derived deltas
        for v in obj.values():
            _walk_numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_numbers(v, out)
    elif isinstance(obj, str):
        out.update(float(n) for n in NUM.findall(obj))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(float(obj))


def numbers_in_text(text: str) -> list[float]:
    text = IDS.sub(" ", TIME.sub(" ", text))
    return [float(n) for n in NUM.findall(text)]


def _max_key(obj: Any, key: str) -> float:
    if isinstance(obj, dict):
        return max(([float(obj[key])] if isinstance(obj.get(key), (int, float)) else []) +
                   [_max_key(v, key) for v in obj.values()], default=0.0)
    if isinstance(obj, list):
        return max((_max_key(v, key) for v in obj), default=0.0)
    return 0.0


def numeric_faithfulness(brief: dict[str, Any] | None, evidence: list[Any]) -> dict[str, Any]:
    """Share of the quantities quoted in the brief that exist in what the tools returned.
    - small integers (<= 10: priorities, 'top 3', '2x') are not counted;
    - simple derived values are accepted (differences of fields of the same record);
    - a whole number of units in the ACTION text is accepted as a transfer quantity
      when it does not exceed what a neighbour can send (max transferable_units).
    Heuristic by design: it catches invented numbers, it does not prove arithmetic."""
    if not brief:
        return {"numeric_faithfulness": 0.0, "unverified": []}
    allowed: set[float] = set()
    _walk_numbers(evidence, allowed)
    allowed_abs = sorted({abs(a) for a in allowed})
    cap = _max_key(evidence, "transferable_units")
    ok = lambda x: any(abs(abs(x) - a) <= max(0.5, 0.01 * a) for a in allowed_abs)
    quoted: list[tuple[float, bool]] = []          # (number, may_be_transfer_quantity)
    for a in brief.get("actions", []):
        quoted += [(x, True) for x in numbers_in_text(a.get("action", ""))]
        quoted += [(x, False) for x in numbers_in_text(a.get("why", ""))]
        quoted += [(float(v), False) for v in a.get("evidence", {}).values()
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
    quoted += [(x, False) for x in numbers_in_text(brief.get("headline", ""))]
    quoted = [(x, t) for x, t in quoted if abs(x) > 10]
    bad = [x for x, t in quoted if not (ok(x) or (t and x == int(x) and 0 < x <= cap))]
    return {"numeric_faithfulness": 1 - len(bad) / len(quoted) if quoted else 1.0, "unverified": bad[:10]}


def score_run(run: dict[str, Any], issues: list[dict[str, Any]], evidence: list[Any]) -> dict[str, Any]:
    brief = run.get("brief")
    actions = brief["actions"] if brief else []
    m = match_issues(actions, issues)
    m.update(numeric_faithfulness(brief, evidence))
    m["valid"] = float(brief is not None)
    m["n_actions"] = len(actions)
    m["n_issues"] = len(issues)
    return m


def brief_to_text(brief: dict[str, Any] | None) -> str:
    if not brief:
        return "(no brief produced)"
    lines = [brief["headline"]]
    for a in brief["actions"]:
        sku = f" [{a['sku']}]" if a.get("sku") else ""
        lines.append(f"{a['priority']}. ({a['issue_type']}{sku}, {a.get('owner', '')}) {a['action']} - {a['why']}")
    return "\n".join(lines)


def dumps(o: Any) -> str:
    return json.dumps(o, ensure_ascii=False, default=str)
