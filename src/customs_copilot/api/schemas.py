# src/customs_copilot/api/schemas.py
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from customs_copilot.graph.workflow import DossierAuditResult

SignOffDecision = Literal["APPROVED", "REJECTED", "ESCALATED"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    active_provider: str
    llm_model: str
    tariff_entries: int
    sample_cache_ready: bool


class AuditResponse(BaseModel):
    cached: bool = False
    elapsed_ms: int = Field(ge=0)
    result: DossierAuditResult


class SignOffRequest(BaseModel):
    declarant_name: str = Field(min_length=2, max_length=120)
    decision: SignOffDecision
    override_reason: str | None = Field(default=None, max_length=1000)
    notes: str | None = Field(default=None, max_length=1000)


class SignOffRecord(BaseModel):
    dossier_id: str
    dossier_status: str
    declarant_name: str
    decision: SignOffDecision
    override_reason: str | None = None
    notes: str | None = None
    signed_at: datetime
