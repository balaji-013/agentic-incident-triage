"""HTTP surface: alert webhook in, incident status out, approval decision in.

Run:  uvicorn triage.api:app --port 8080
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from triage.config import Settings
from triage.models import Alert, Approval
from triage.service import IncidentService

log = logging.getLogger(__name__)


def create_app(service: IncidentService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = service or IncidentService(Settings.from_env())
        async with svc:
            app.state.service = svc
            yield

    app = FastAPI(title="Agentic Incident Triage", version="0.1.0", lifespan=lifespan)

    def svc(request: Request) -> IncidentService:
        return request.app.state.service

    @app.get("/healthz")
    async def healthz(request: Request) -> dict[str, Any]:
        s = svc(request)
        return {"status": "ok", "llm": s.settings.llm_provider, "mcp_tools": s.gateway.tool_names}

    @app.post("/alerts", status_code=202)
    async def receive_alert(alert: Alert, background: BackgroundTasks, request: Request):
        s = svc(request)
        incident_id, created = await s.open_incident(alert)
        if created:
            background.add_task(_run_safely, s, incident_id, alert)
        return JSONResponse(
            status_code=202 if created else 200,
            content={"incident_id": incident_id, "created": created},
        )

    @app.get("/incidents")
    async def list_incidents(request: Request) -> list[dict[str, Any]]:
        s = svc(request)
        out = []
        for iid in s.list_ids():
            snap = await s.get(iid)
            out.append({"incident_id": iid, "status": snap["status"] if snap else "queued"})
        return out

    @app.get("/incidents/{incident_id}")
    async def get_incident(incident_id: str, request: Request) -> dict[str, Any]:
        snap = await svc(request).get(incident_id)
        if snap is None:
            raise HTTPException(404, f"Unknown incident {incident_id}")
        return snap

    @app.post("/incidents/{incident_id}/decision")
    async def decide(incident_id: str, approval: Approval, request: Request) -> dict[str, Any]:
        try:
            return await svc(request).decide(incident_id, approval)
        except KeyError:
            raise HTTPException(404, f"Unknown incident {incident_id}") from None
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    return app


async def _run_safely(service: IncidentService, incident_id: str, alert: Alert) -> None:
    try:
        await service.run(incident_id, alert)
    except Exception:
        log.exception("Incident %s run crashed", incident_id)


app = create_app()
