"""A provider-agnostic tool-using agent loop.

The protocol is plain JSON ({"tool_calls": [...]} or {"final": ...}) rather than
each vendor's native function-calling format, so the same agent runs unchanged
on Gemini, OpenAI-compatible servers and small local models.

Robustness and cost controls built into the loop:
- several tool calls per step (fewer round trips, fewer re-sent tokens),
- a step budget, then a forced "answer now" turn,
- tolerant JSON parsing, one repair turn with the validation error,
- cascade: if the output is still invalid and routing allows it, the whole
  agent is re-run once on the large model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Type

from pydantic import BaseModel, ValidationError

from ..llm.base import LLMError
from ..llm.client import CostTracker, LLMClient, Router
from ..llm.jsonutil import parse_json
from ..tools.registry import ToolRegistry, compact
from .prompts import ROLE_TOOLS, system_prompt

MAX_CALLS_PER_STEP = 5


@dataclass
class AgentResult:
    role: str
    output: BaseModel | None
    model: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    escalated: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.output is not None


@dataclass
class AgentEnv:
    client: LLMClient
    router: Router
    tracker: CostTracker
    tools: ToolRegistry
    evidence: list[Any]
    shared_prefix: bool = False   # prompt layout, see prompts.system_prompt


def _say(messages: list[dict[str, str]], text: str) -> None:
    """Append a user turn, merging with the previous one so roles keep alternating."""
    if messages[-1]["role"] == "user":
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n\n" + text}
    else:
        messages.append({"role": "user", "content": text})


def run_agent(env: AgentEnv, role: str, task: str, out_model: Type[BaseModel], *, max_steps: int = 4,
              meta: dict[str, Any] | None = None, escalated: bool = False,
              prior: list[dict[str, str]] | None = None) -> AgentResult:
    allowed = ROLE_TOOLS[role]
    system = system_prompt(role, env.tools.schema_text, env.shared_prefix)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    # Continuing an earlier conversation (e.g. a revision) keeps the old prefix
    # byte-identical, so the provider can bill it at the cached-input price.
    messages += list(prior or [])
    model = env.router.model_for(role, env.tracker, escalated=escalated)
    result = AgentResult(role=role, output=None, model=model, escalated=escalated)
    repairs_left = 1
    forced = False
    step = 0
    while True:
        if step >= max_steps and not forced:
            _say(messages, "Step budget reached. Reply now with your \"final\" answer.")
            forced = True
        try:
            res = env.client.chat(messages, role=role, model_alias=model, tracker=env.tracker, meta=meta,
                                  escalated=escalated)
        except LLMError as e:   # one failed call must not kill the other agents of the brief
            # No cascade here: it is for invalid answers. The provider already retried this call, and
            # an endpoint that is down or refuses the key fails the same way for the large model.
            result.error = str(e)
            return result
        result.latency_ms += res.record.latency_ms
        step += 1
        error = None
        try:
            obj = parse_json(res.text)
            if not isinstance(obj, dict):
                raise ValueError("top-level JSON must be an object")
        except ValueError as e:
            obj, error = None, f"Your reply was not a valid JSON object ({e})."

        if obj is not None and "final" in obj:
            try:
                result.output = out_model.model_validate(obj["final"])
                result.steps.append({"thought": obj.get("thought", ""), "final": True})
                return result
            except ValidationError as e:
                error = "Your final answer does not match the output schema: " + "; ".join(
                    f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5])
        elif obj is not None and obj.get("tool_calls") and allowed and not forced:
            calls = obj["tool_calls"]
            calls = (calls if isinstance(calls, list) else [calls])[:MAX_CALLS_PER_STEP]   # one call sent without the list
            outputs = []
            t0 = time.perf_counter()
            for c in calls:
                name = c.get("name", "") if isinstance(c, dict) else ""
                args = c.get("args", {}) if isinstance(c, dict) else {}
                outputs.append({"tool": name, "args": args,
                                "result": env.tools.call(name, args, allowed, env.evidence)})
            result.latency_ms += (time.perf_counter() - t0) * 1000
            result.steps.append({"thought": obj.get("thought", ""), "tool_calls": [{"name": o["tool"], "args": o["args"]} for o in outputs]})
            messages.append({"role": "assistant", "content": compact(obj)})
            messages.append({"role": "user", "content": "TOOL_RESULTS:\n" + compact(outputs)})
            continue
        elif obj is not None:
            error = "Reply with either \"tool_calls\" or \"final\"." if not forced else "Reply with \"final\" now."

        # invalid output: mark the call, then repair once, then give up / escalate
        res.record.ok = False
        if repairs_left > 0 and step <= max_steps + 1:
            repairs_left -= 1
            messages.append({"role": "assistant", "content": res.text[:2000]})
            _say(messages, error + " Reply again with one valid JSON object.")
            continue
        result.error = f"{error} ({res.record.note})" if res.record.note else error
        break

    # over 80% of the budget the router would send the retry to the small model again: same call, same failure
    if not escalated and env.router.can_escalate and not env.tracker.over_budget(0.8):
        env.tracker.event(f"cascade: {role} escalated to large after invalid output")
        retry = run_agent(env, role, task, out_model, max_steps=max_steps, meta=meta, escalated=True, prior=prior)
        retry.latency_ms += result.latency_ms
        return retry
    return result
