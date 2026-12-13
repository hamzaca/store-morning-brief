"""Structured outputs of every agent (validated with pydantic)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

ISSUE_TYPES = ("stockout", "demand_spike", "demand_drop", "low_stock", "promo_underperform",
               "staff_shortage", "weather_shift", "local_event", "other")


def _norm_type(v: Any) -> str:
    s = str(v or "other").strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {"stock_out": "stockout", "out_of_stock": "stockout", "spike": "demand_spike",
               "understaffed": "staff_shortage", "staffing": "staff_shortage", "weather": "weather_shift",
               "event": "local_event", "promo": "promo_underperform", "promotion_underperform": "promo_underperform"}
    s = aliases.get(s, s)
    return s if s in ISSUE_TYPES else "other"


def _norm_sku(v: Any) -> str | None:
    if v in (None, "", "null", "None", "n/a", "N/A"):
        return None
    return str(v).strip().upper()


class Finding(BaseModel):
    type: str
    title: str
    sku: str | None = None
    severity: int = Field(2, ge=1, le=3)
    evidence: dict[str, Any] = Field(default_factory=dict)
    needs_investigation: bool = False

    @field_validator("type", mode="before")
    @classmethod
    def _type(cls, v: Any) -> str:
        return _norm_type(v)

    @field_validator("sku", mode="before")
    @classmethod
    def _sku(cls, v: Any) -> str | None:
        return _norm_sku(v)

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v: Any) -> int:
        try:
            return min(3, max(1, int(v)))
        except (TypeError, ValueError):
            return 2


class SpecialistOutput(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class Investigation(BaseModel):
    finding: str
    sku: str | None = None
    root_cause: str
    recommended_action: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(0.5, ge=0, le=1)

    @field_validator("sku", mode="before")
    @classmethod
    def _sku(cls, v: Any) -> str | None:
        return _norm_sku(v)


class Action(BaseModel):
    priority: int = Field(ge=1, le=10)
    issue_type: str
    sku: str | None = None
    action: str
    why: str
    owner: str = "store_manager"
    evidence: dict[str, Any] = Field(default_factory=dict)

    @field_validator("issue_type", mode="before")
    @classmethod
    def _type(cls, v: Any) -> str:
        return _norm_type(v)

    @field_validator("sku", mode="before")
    @classmethod
    def _sku(cls, v: Any) -> str | None:
        return _norm_sku(v)


class Brief(BaseModel):
    headline: str
    actions: list[Action] = Field(min_length=1, max_length=6)


class Critique(BaseModel):
    ok: bool
    problems: list[str] = Field(default_factory=list)
