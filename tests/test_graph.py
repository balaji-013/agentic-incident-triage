"""End-to-end runs of the LangGraph workflow with MCP servers and the scripted LLM."""

from __future__ import annotations

import pytest

from triage.fake_llm import ScriptedIncidentLLM
from triage.models import Approval

from .conftest import make_alert


def nodes(state) -> list[str]:
    return [ev["node"] for ev in state["trace"]]


async def test_code_regression_pauses_for_approval_then_rolls_back(make_service, notifier):
    async with make_service() as svc:
        alert = make_alert("checkout-api")
        iid, created = await svc.open_incident(alert)
        state = await svc.run(iid, alert)

        assert created
        assert state["status"] == "awaiting_approval"
        assert state["pending_approval"]["plan"]["action"] == "rollback"
        assert state["plan"]["target_version"] == "v1.41.3"
        assert state["code_findings"]["suspect_commit"] == "a1b9c3e"
        assert nodes(state) == [
            "supervisor",
            "log_agent",
            "supervisor",
            "code_agent",
            "supervisor",
            "remediation_agent",
            "validate_plan",
            "request_approval",
        ]
        assert "execute_remediation" not in [c["tool"] for c in svc.gateway.call_log]

        state = await svc.decide(iid, Approval(approved=True, approver="sre@corp"))

    assert state["status"] == "resolved"
    assert state["execution"]["result"]["command"] == "argocd app rollback checkout-api --revision v1.41.3"
    assert state["execution"]["result"]["approved_by"] == "sre@corp"
    assert any("awaiting approval" in m for m in notifier.messages)


async def test_capacity_incident_skips_code_agent_and_scales_up(make_service):
    async with make_service() as svc:
        alert = make_alert("search-api", alert_name="HighLatency")
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
        assert "code_agent" not in nodes(state)
        assert state["log_findings"]["suspected_category"] == "capacity"
        assert state["plan"]["action"] == "scale_up"
        state = await svc.decide(iid, Approval(approved=True, approver="sre"))
    assert state["execution"]["result"]["command"] == "kubectl scale deployment/search-api --replicas=6"


async def test_rejection_ends_without_executing(make_service):
    async with make_service() as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        await svc.run(iid, alert)
        state = await svc.decide(iid, Approval(approved=False, approver="sre", comment="too risky"))
        executed = [c["tool"] for c in svc.gateway.call_log]
    assert state["status"] == "rejected"
    assert state["execution"] is None
    assert "execute_remediation" not in executed


async def test_guardrail_violation_triggers_replan_with_feedback(make_service):
    async with make_service(ScriptedIncidentLLM(bad_first_plan=True)) as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] == "awaiting_approval"
    assert state["plan_attempts"] == 2
    assert state["plan"]["target_version"] == "v1.41.3"
    notes = [ev.get("note", "") for ev in state["trace"] if ev["node"] == "validate_plan"]
    assert "not in deploy history" in notes[0] and notes[1] == "passed"


async def test_guardrail_escalates_when_retries_exhausted(make_service, notifier):
    async with make_service(ScriptedIncidentLLM(bad_first_plan=True), max_plan_attempts=1) as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] == "escalated"
    assert state["pending_approval"] is None
    assert any("escalated" in m for m in notifier.messages)


async def test_invalid_supervisor_route_falls_back_deterministically(make_service):
    async with make_service(ScriptedIncidentLLM(bad_supervisor=True)) as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] == "awaiting_approval"
    sup_notes = [ev["note"] for ev in state["trace"] if ev["node"] == "supervisor"]
    assert all("rejected by precondition check" in n for n in sup_notes)


async def test_llm_outage_escalates_instead_of_crashing(make_service):
    class Broken(ScriptedIncidentLLM):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            from langchain_core.messages import SystemMessage

            if "ROLE: log_agent" in next(m.text for m in messages if isinstance(m, SystemMessage)):
                raise ConnectionError("API unavailable")
            return super()._generate(messages, stop, run_manager, **kw)

    async with make_service(Broken()) as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] == "escalated"
    assert "log_agent failed" in state["error"]


async def test_duplicate_alert_is_deduplicated_while_open(make_service):
    async with make_service() as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        await svc.run(iid, alert)
        again, created = await svc.open_incident(alert)
    assert again == iid and not created


async def test_cannot_decide_twice(make_service):
    async with make_service() as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        await svc.run(iid, alert)
        await svc.decide(iid, Approval(approved=True, approver="a"))
        with pytest.raises(RuntimeError, match="not awaiting approval"):
            await svc.decide(iid, Approval(approved=True, approver="b"))


async def test_unparseable_supervisor_output_falls_back(make_service):
    class Garbage(ScriptedIncidentLLM):
        def _supervisor(self, task):
            from langchain_core.messages import AIMessage

            return AIMessage(content='```json\n{"next": "deploy_to_prod_now"}\n```')

    async with make_service(Garbage()) as svc:
        alert = make_alert()
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] == "awaiting_approval"
    assert all("Invalid supervisor output" in ev["note"] for ev in state["trace"] if ev["node"] == "supervisor")
