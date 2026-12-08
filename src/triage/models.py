"""Typed contracts between agents. Every LLM output is validated against one of these."""

from __future__ import annotations

import hashlib
import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

AgentName = Literal["log_agent", "code_agent", "remediation_agent"]
Action = Literal["rollback", "restart", "scale_up", "no_action"]


class Alert(BaseModel):
    source: str = "webhook"
    alert_name: str
    service: str
    severity: Literal["critical", "high", "warning", "low"] = "high"
    summary: str
    labels: dict[str, str] = Field(default_factory=dict)
    fired_at: str | None = None

    def fingerprint(self) -> str:
        """Stable id so duplicate webhook deliveries map to one incident."""
        key = f"{self.source}|{self.alert_name}|{self.service}|{self.labels.get('env', '')}"
        return hashlib.sha256(key.encode()).hexdigest()[:12]


class RouteDecision(BaseModel):
    next: AgentName
    reason: str = ""


class LogFindings(BaseModel):
    summary: str
    error_signature: str | None = Field(None, description="The dominant error, e.g. an exception + location")
    suspected_category: Literal["code_regression", "capacity", "dependency", "config", "unknown"] = "unknown"
    started_at: str | None = None
    evidence: list[str] = Field(default_factory=list)


class CodeFindings(BaseModel):
    summary: str
    suspect_commit: str | None = None
    suspect_reason: str | None = None
    current_version: str | None = None
    last_good_version: str | None = None
    known_versions: list[str] = Field(default_factory=list)


class RemediationPlan(BaseModel):
    action: Action
    service: str
    target_version: str | None = None
    replicas: int | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    root_cause: str
    rca_markdown: str


class Approval(BaseModel):
    approved: bool
    approver: str
    comment: str = ""


class TraceEvent(TypedDict, total=False):
    node: str
    duration_ms: float
    tool_calls: list[str]
    input_tokens: int
    output_tokens: int
    note: str


class IncidentState(TypedDict, total=False):
    incident_id: str
    alert: dict[str, Any]
    log_findings: dict[str, Any] | None
    code_findings: dict[str, Any] | None
    plan: dict[str, Any] | None
    plan_attempts: int
    guardrail_feedback: list[str]
    approval: dict[str, Any] | None
    execution: dict[str, Any] | None
    status: str
    error: str | None
    next_agent: str | None
    supervisor_steps: int
    trace: Annotated[list[TraceEvent], operator.add]
