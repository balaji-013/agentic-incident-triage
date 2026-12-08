"""The LangGraph state machine.

    START -> supervisor <-> {log_agent, code_agent}
             supervisor  -> remediation_agent -> validate_plan --(violations, retry)--> remediation_agent
                                                              --(ok)--> request_approval -> human_approval
                                                              --(no_action / out of retries)--> END
             human_approval --(approved)--> execute -> END
                            --(rejected)--> END

Every node appends a trace event (latency, tool calls, tokens) so runs are observable end to end.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from triage.agents import AgentRun, ask_structured, run_tool_agent
from triage.config import Settings
from triage.guardrails import validate_plan
from triage.models import (
    Alert,
    Approval,
    CodeFindings,
    IncidentState,
    LogFindings,
    RemediationPlan,
    RouteDecision,
)
from triage.notifier import Notifier
from triage.tools import MCPToolGateway

log = logging.getLogger(__name__)

AGENT_TOOLS = {
    "log_agent": ["query_logs", "get_metrics"],
    "code_agent": ["get_deploy_history", "list_recent_commits", "get_commit_diff"],
    # Read-only on purpose: remediation is executed by a separate node, only after human approval.
    "remediation_agent": ["get_deploy_history", "get_metrics"],
}


def _event(node: str, started: float, run: AgentRun | None = None, note: str = "") -> dict[str, Any]:
    ev: dict[str, Any] = {"node": node, "duration_ms": round((time.perf_counter() - started) * 1000, 1)}
    if run:
        ev.update(tool_calls=run.tool_calls, input_tokens=run.input_tokens, output_tokens=run.output_tokens)
    if note:
        ev["note"] = note
    return ev


def _context(state: IncidentState) -> str:
    """Shared, line-oriented context block handed to every agent."""
    alert = state["alert"]

    def dump(v: Any) -> str:
        return json.dumps(v, separators=(",", ":")) if v else "none"

    return (
        f"INCIDENT: {state['incident_id']}\n"
        f"SERVICE: {alert['service']}\n"
        f"ALERT: {dump(alert)}\n"
        f"LOG_FINDINGS: {dump(state.get('log_findings'))}\n"
        f"CODE_FINDINGS: {dump(state.get('code_findings'))}\n"
    )


def build_graph(
    llm: BaseChatModel,
    gateway: MCPToolGateway,
    settings: Settings,
    notifier: Notifier,
    checkpointer: BaseCheckpointSaver | None = None,
):
    # ---- supervisor ----------------------------------------------------------------------------
    def deterministic_route(state: IncidentState) -> str:
        if not state.get("log_findings"):
            return "log_agent"
        category = state["log_findings"].get("suspected_category")
        if not state.get("code_findings") and category != "capacity":
            return "code_agent"
        return "remediation_agent"

    def allowed_routes(state: IncidentState) -> set[str]:
        routes = set()
        if not state.get("log_findings"):
            routes.add("log_agent")
        else:
            routes.add("remediation_agent")
            if not state.get("code_findings"):
                routes.add("code_agent")
        return routes

    async def supervisor(state: IncidentState) -> dict[str, Any]:
        started = time.perf_counter()
        steps = state.get("supervisor_steps", 0) + 1
        if steps > settings.max_supervisor_steps:
            return {
                "status": "escalated",
                "error": "Supervisor step budget exhausted",
                "next_agent": None,
                "trace": [_event("supervisor", started, note="step budget exhausted")],
            }
        run: AgentRun | None = None
        try:
            decision, run = await ask_structured(
                llm, role="supervisor", task=_context(state), output_model=RouteDecision
            )
            nxt, note = decision.next, decision.reason
            if nxt not in allowed_routes(state):
                nxt = deterministic_route(state)
                note = f"LLM route '{decision.next}' rejected by precondition check; fell back to {nxt}"
        except (ValueError, ValidationError) as exc:
            nxt = deterministic_route(state)
            note = f"Invalid supervisor output ({type(exc).__name__}); fell back to {nxt}"
        return {
            "next_agent": nxt,
            "supervisor_steps": steps,
            "status": "investigating",
            "trace": [_event("supervisor", started, run, note=f"-> {nxt}: {note}")],
        }

    # ---- workers -------------------------------------------------------------------------------
    async def _worker(name: str, state: IncidentState, task: str, output_model, key: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result, run = await run_tool_agent(
                llm,
                gateway,
                role=name,
                task=task,
                allowed_tools=AGENT_TOOLS[name],
                output_model=output_model,
                max_steps=settings.max_agent_tool_steps,
            )
        except Exception as exc:  # LLM/API failure: stop safely and hand to a human
            log.exception("%s failed", name)
            return {
                "status": "escalated",
                "error": f"{name} failed: {type(exc).__name__}: {exc}",
                "trace": [_event(name, started, note="failed")],
            }
        return {key: result.model_dump(), "trace": [_event(name, started, run)]}

    async def log_agent(state: IncidentState) -> dict[str, Any]:
        task = _context(state) + "\nInvestigate the logs and metrics for SERVICE."
        return await _worker("log_agent", state, task, LogFindings, "log_findings")

    async def code_agent(state: IncidentState) -> dict[str, Any]:
        task = _context(state) + "\nCorrelate the error signature with recent deploys and commits."
        return await _worker("code_agent", state, task, CodeFindings, "code_findings")

    async def remediation_agent(state: IncidentState) -> dict[str, Any]:
        feedback = state.get("guardrail_feedback") or []
        task = (
            _context(state)
            + f"GUARDRAIL_FEEDBACK: {json.dumps(feedback) if feedback else 'none'}\n"
            + "\nWrite the RCA and propose one remediation."
        )
        out = await _worker("remediation_agent", state, task, RemediationPlan, "plan")
        out["plan_attempts"] = state.get("plan_attempts", 0) + 1
        return out

    # ---- guardrails + HITL ---------------------------------------------------------------------
    async def validate(state: IncidentState) -> dict[str, Any]:
        started = time.perf_counter()
        plan = RemediationPlan.model_validate(state["plan"])
        code = CodeFindings.model_validate(state["code_findings"]) if state.get("code_findings") else None
        errors = validate_plan(plan, alert_service=state["alert"]["service"], code_findings=code, settings=settings)
        if plan.action == "no_action" and not errors:
            await notifier.send(f":mag: *{state['incident_id']}* needs human investigation: {plan.root_cause}")
            return {"status": "needs_investigation", "trace": [_event("validate_plan", started, note="no_action")]}
        if errors:
            exhausted = state.get("plan_attempts", 0) >= settings.max_plan_attempts
            if exhausted:
                await notifier.send(
                    f":rotating_light: *{state['incident_id']}* escalated: plan failed guardrails: {errors}"
                )
            return {
                "guardrail_feedback": errors,
                "status": "escalated" if exhausted else "replanning",
                "error": "Plan failed guardrails after retries" if exhausted else None,
                "trace": [_event("validate_plan", started, note=f"violations: {errors}")],
            }
        return {
            "guardrail_feedback": [],
            "status": "plan_validated",
            "trace": [_event("validate_plan", started, note="passed")],
        }

    async def request_approval(state: IncidentState) -> dict[str, Any]:
        started = time.perf_counter()
        plan = state["plan"]
        target = f" -> {plan['target_version']}" if plan.get("target_version") else ""
        await notifier.send(
            f":warning: *{state['incident_id']}* `{plan['service']}` awaiting approval\n"
            f"Proposed: *{plan['action']}*{target} (confidence {plan['confidence']:.0%})\n"
            f"{plan['rca_markdown']}\n"
            f"Approve: POST /incidents/{state['incident_id']}/decision"
        )
        return {"status": "awaiting_approval", "trace": [_event("request_approval", started)]}

    async def human_approval(state: IncidentState) -> dict[str, Any]:
        # Execution pauses here; the checkpointer persists state until a human resumes the thread.
        raw = interrupt({"incident_id": state["incident_id"], "plan": state["plan"]})
        started = time.perf_counter()
        try:
            decision = Approval.model_validate(raw)
        except ValidationError as exc:
            decision = Approval(approved=False, approver="system", comment=f"Invalid decision payload: {exc}")
        return {
            "approval": decision.model_dump(),
            "status": "approved" if decision.approved else "rejected",
            "trace": [_event("human_approval", started, note=f"{decision.approver}: {decision.approved}")],
        }

    async def execute(state: IncidentState) -> dict[str, Any]:
        started = time.perf_counter()
        plan = state["plan"]
        args = {
            "action": plan["action"],
            "service": plan["service"],
            "dry_run": settings.remediation_dry_run,
            "approved_by": state["approval"]["approver"],
            "incident_id": state["incident_id"],
        }
        if plan.get("target_version"):
            args["target_version"] = plan["target_version"]
        if plan.get("replicas"):
            args["replicas"] = plan["replicas"]
        result = await gateway.call("execute_remediation", args)
        status = "resolved" if result.ok else "remediation_failed"
        summary = (
            (result.data or {}).get("command", result.content) if isinstance(result.data, dict) else result.content
        )
        await notifier.send(f":white_check_mark: *{state['incident_id']}* {status}: {summary}")
        return {
            "execution": {"ok": result.ok, "result": result.data or result.content},
            "status": status,
            "trace": [_event("execute", started, note=status)],
        }

    # ---- routing -------------------------------------------------------------------------------
    def after_supervisor(state: IncidentState) -> str:
        return END if state.get("status") == "escalated" else state["next_agent"]

    def after_worker(state: IncidentState) -> str:
        return END if state.get("status") == "escalated" else "supervisor"

    def after_remediation(state: IncidentState) -> str:
        return END if state.get("status") == "escalated" else "validate_plan"

    def after_validate(state: IncidentState) -> str:
        status = state.get("status")
        if status in {"escalated", "needs_investigation"}:
            return END
        if status == "replanning":
            return "remediation_agent"
        return "request_approval"

    def after_approval(state: IncidentState) -> str:
        return "execute" if state.get("status") == "approved" else END

    g = StateGraph(IncidentState)
    g.add_node("supervisor", supervisor)
    g.add_node("log_agent", log_agent)
    g.add_node("code_agent", code_agent)
    g.add_node("remediation_agent", remediation_agent)
    g.add_node("validate_plan", validate)
    g.add_node("request_approval", request_approval)
    g.add_node("human_approval", human_approval)
    g.add_node("execute", execute)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor, ["log_agent", "code_agent", "remediation_agent", END])
    g.add_conditional_edges("log_agent", after_worker, ["supervisor", END])
    g.add_conditional_edges("code_agent", after_worker, ["supervisor", END])
    g.add_conditional_edges("remediation_agent", after_remediation, ["validate_plan", END])
    g.add_conditional_edges("validate_plan", after_validate, ["remediation_agent", "request_approval", END])
    g.add_edge("request_approval", "human_approval")
    g.add_conditional_edges("human_approval", after_approval, ["execute", END])
    g.add_edge("execute", END)
    return g.compile(checkpointer=checkpointer)


def initial_state(incident_id: str, alert: Alert) -> IncidentState:
    return {
        "incident_id": incident_id,
        "alert": alert.model_dump(),
        "log_findings": None,
        "code_findings": None,
        "plan": None,
        "plan_attempts": 0,
        "guardrail_feedback": [],
        "approval": None,
        "execution": None,
        "status": "open",
        "error": None,
        "next_agent": None,
        "supervisor_steps": 0,
        "trace": [],
    }
