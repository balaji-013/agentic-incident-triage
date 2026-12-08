"""Incident lifecycle on top of the compiled graph: start, inspect, approve/reject."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from triage.config import Settings
from triage.graph import build_graph, initial_state
from triage.llm import build_llm
from triage.models import Alert, Approval
from triage.notifier import Notifier, build_notifier
from triage.tools import MCPToolGateway

OPEN_STATUSES = {"open", "investigating", "replanning", "plan_validated", "awaiting_approval", "approved"}


class IncidentService:
    """Owns the MCP gateway and the compiled graph. One LangGraph thread per incident.

    The checkpointer is in-memory here; swap in `langgraph-checkpoint-postgres` (PostgresSaver) to
    survive restarts and let any replica resume an approval.
    """

    def __init__(self, settings: Settings, *, llm=None, notifier: Notifier | None = None, checkpointer=None):
        self.settings = settings
        self.llm = llm or build_llm(settings)
        self.notifier = notifier or build_notifier(settings.slack_webhook_url)
        self.checkpointer = checkpointer or InMemorySaver()
        self.gateway = MCPToolGateway(settings.mcp_transport)
        self.graph = None
        self._by_fingerprint: dict[str, str] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def __aenter__(self) -> IncidentService:
        await self.gateway.__aenter__()
        self.graph = build_graph(self.llm, self.gateway, self.settings, self.notifier, self.checkpointer)
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.gateway.__aexit__(*exc)

    @staticmethod
    def _config(incident_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": incident_id}, "recursion_limit": 50}

    def _lock(self, incident_id: str) -> asyncio.Lock:
        return self._locks.setdefault(incident_id, asyncio.Lock())

    async def open_incident(self, alert: Alert) -> tuple[str, bool]:
        """Return (incident_id, created). Duplicate deliveries of an open alert are deduplicated."""
        fp = alert.fingerprint()
        existing = self._by_fingerprint.get(fp)
        if existing:
            snapshot = await self.get(existing)
            if snapshot and snapshot["status"] in OPEN_STATUSES:
                return existing, False
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        self._by_fingerprint[fp] = incident_id
        return incident_id, True

    async def run(self, incident_id: str, alert: Alert) -> dict[str, Any]:
        async with self._lock(incident_id):
            await self.graph.ainvoke(initial_state(incident_id, alert), self._config(incident_id))
        return await self.get(incident_id)

    async def decide(self, incident_id: str, approval: Approval) -> dict[str, Any]:
        async with self._lock(incident_id):
            snapshot = await self.get(incident_id)
            if snapshot is None:
                raise KeyError(incident_id)
            if snapshot["status"] != "awaiting_approval" or not snapshot["pending_approval"]:
                raise RuntimeError(f"Incident {incident_id} is not awaiting approval (status={snapshot['status']})")
            await self.graph.ainvoke(Command(resume=approval.model_dump()), self._config(incident_id))
        return await self.get(incident_id)

    async def get(self, incident_id: str) -> dict[str, Any] | None:
        snap = await self.graph.aget_state(self._config(incident_id))
        if not snap.values:
            return None
        pending = [i.value for task in snap.tasks for i in task.interrupts]
        values = dict(snap.values)
        values["pending_approval"] = pending[0] if pending else None
        return values

    def list_ids(self) -> list[str]:
        return list(self._by_fingerprint.values())
