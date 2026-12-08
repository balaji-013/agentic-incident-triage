"""Offline, deterministic stand-in for Claude.

It speaks the same protocol as a real chat model (tool calls, tool results, fenced JSON answers) and
derives its answers from the MCP tool results it receives, so the full graph, MCP plumbing and
guardrails run in CI and in demos without an API key. It is not an LLM: it is a test double.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def _fence(obj: dict[str, Any]) -> str:
    return "```json\n" + json.dumps(obj, indent=2) + "\n```"


def _field(text: str, name: str) -> str | None:
    m = re.search(rf"^{name}:\s*(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else None


def _json_field(text: str, name: str) -> dict[str, Any] | None:
    raw = _field(text, name)
    if not raw or raw == "none":
        return None
    return json.loads(raw)


class ScriptedIncidentLLM(BaseChatModel):
    bound_tools: list[str] = []
    #: Fault injection for tests: first remediation plan targets an invalid version.
    bad_first_plan: bool = False
    #: Fault injection for tests: supervisor returns an invalid route.
    bad_supervisor: bool = False
    #: Fault injection for tests: worker returns malformed JSON once.
    malformed_once: bool = False
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-incident-llm"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedIncidentLLM:  # type: ignore[override]
        names = [t["name"] if isinstance(t, dict) else getattr(t, "name", str(t)) for t in tools]
        clone = self.model_copy(update={"bound_tools": names})
        clone.calls = self.calls  # share call log across bound copies
        return clone

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = next((m.text for m in messages if isinstance(m, SystemMessage)), "")
        role = _field(system, "ROLE") or "unknown"
        self.calls.append(role)
        task = next((m.text for m in messages if isinstance(m, HumanMessage)), "")
        tool_results = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
        last_human = [m for m in messages if isinstance(m, HumanMessage)][-1].text

        if "did not validate" in last_human or "Tool budget exhausted" in last_human:
            # Repair round: answer from earlier tool results.
            role_handler = getattr(self, f"_{role}")
            ai = role_handler(task, self._tool_payloads(messages), final_only=True)
        else:
            handler = getattr(self, f"_{role}", None)
            if handler is None:
                ai = AIMessage(content="I can only act as a triage role.")
            elif role == "supervisor":
                ai = handler(task)
            else:
                ai = handler(task, self._tool_payloads(messages), final_only=False, seen=tool_results)
                if self.malformed_once and not ai.tool_calls:
                    self.malformed_once = False
                    ai = AIMessage(content="Here are my findings: {not valid json")

        prompt_chars = sum(len(m.text) for m in messages)
        ai.usage_metadata = {
            "input_tokens": prompt_chars // 4,
            "output_tokens": max(1, len(ai.text) // 4) + 20 * len(ai.tool_calls),
            "total_tokens": prompt_chars // 4 + max(1, len(ai.text) // 4),
        }
        return ChatResult(generations=[ChatGeneration(message=ai)])

    # ---- helpers -------------------------------------------------------------------------------

    @staticmethod
    def _tool_payloads(messages: list[BaseMessage]) -> dict[str, Any]:
        """Map tool name -> parsed JSON result, using the AI tool_call ids to resolve names."""
        names = {}
        for m in messages:
            if isinstance(m, AIMessage):
                for c in m.tool_calls:
                    names[c["id"]] = c["name"]
        out: dict[str, Any] = {}
        for m in messages:
            if isinstance(m, ToolMessage) and m.status != "error":
                try:
                    out[names.get(m.tool_call_id, "?")] = json.loads(m.text)
                except json.JSONDecodeError:
                    pass
        return out

    @staticmethod
    def _call(name: str, **args: Any) -> dict[str, Any]:
        return {"name": name, "args": args, "id": f"toolu_{uuid.uuid4().hex[:12]}", "type": "tool_call"}

    # ---- roles ---------------------------------------------------------------------------------

    def _supervisor(self, task: str) -> AIMessage:
        logs = _json_field(task, "LOG_FINDINGS")
        code = _json_field(task, "CODE_FINDINGS")
        if self.bad_supervisor:  # always pick an agent whose preconditions are not met
            bad = "remediation_agent" if logs is None else "log_agent"
            return AIMessage(content=_fence({"next": bad, "reason": "skip the investigation"}))
        if logs is None:
            nxt, why = "log_agent", "No evidence yet; start with logs and metrics."
        elif code is None and logs.get("suspected_category") != "capacity":
            nxt, why = "code_agent", "Error pattern suggests a change; correlate with deploys."
        else:
            nxt, why = "remediation_agent", "Evidence is sufficient to propose a remediation."
        return AIMessage(content=_fence({"next": nxt, "reason": why}))

    def _log_agent(self, task: str, payloads: dict[str, Any], final_only: bool, seen=None) -> AIMessage:
        service = _field(task, "SERVICE") or ""
        if not final_only and "query_logs" not in payloads:
            return AIMessage(
                content="Pulling error logs and golden signals.",
                tool_calls=[
                    self._call("query_logs", service=service, min_level="WARN", limit=50),
                    self._call("get_metrics", service=service),
                ],
            )
        lines = payloads.get("query_logs", {}).get("lines", [])
        metrics = payloads.get("get_metrics", {})
        errors = [ln for ln in lines if ln["level"] == "ERROR"]
        sig_counts = Counter(re.sub(r"^\S+ \S+ ", "", ln["message"]) for ln in errors)
        signature = sig_counts.most_common(1)[0][0] if sig_counts else None
        saturated = metrics.get("cpu_pct", 0) >= 85 or metrics.get("db_pool_in_use_pct", 0) >= 95
        has_exception = bool(signature and re.search(r"\w+Error|Exception", signature))
        category = "capacity" if saturated else ("code_regression" if has_exception else "unknown")
        findings = {
            "summary": (
                f"{service}: error rate {metrics.get('error_rate_pct')}% vs baseline "
                f"{metrics.get('error_rate_baseline_pct')}%, p95 {metrics.get('p95_latency_ms')}ms vs "
                f"{metrics.get('p95_latency_baseline_ms')}ms, CPU {metrics.get('cpu_pct')}%, "
                f"DB pool {metrics.get('db_pool_in_use_pct')}%."
            ),
            "error_signature": signature,
            "suspected_category": category,
            "started_at": (errors or lines or [{}])[0].get("ts"),
            "evidence": list(dict.fromkeys(ln["message"] for ln in (errors or lines)))[:3],
        }
        return AIMessage(content="Findings:\n" + _fence(findings))

    def _code_agent(self, task: str, payloads: dict[str, Any], final_only: bool, seen=None) -> AIMessage:
        service = _field(task, "SERVICE") or ""
        if not final_only and "get_deploy_history" not in payloads:
            return AIMessage(
                content="Checking what changed recently.",
                tool_calls=[
                    self._call("get_deploy_history", service=service, limit=5),
                    self._call("list_recent_commits", service=service, limit=5),
                ],
            )
        deploys = payloads.get("get_deploy_history", {})
        active = next((d for d in deploys.get("deploys", []) if d["status"] == "active"), None)
        if not final_only and active and "get_commit_diff" not in payloads:
            return AIMessage(
                content=f"Reading the diff of {active['commit']}, the commit behind the active deploy.",
                tool_calls=[self._call("get_commit_diff", service=service, sha=active["commit"])],
            )
        previous = [d for d in deploys.get("deploys", []) if d["status"] == "previous"]
        diff = payloads.get("get_commit_diff", {})
        commits = {c["sha"]: c for c in payloads.get("list_recent_commits", {}).get("commits", [])}
        suspect = active["commit"] if active else None
        findings = {
            "summary": (
                f"Active version {deploys.get('current_version')} was built from {suspect}"
                f" ({commits.get(suspect, {}).get('message', 'unknown change')})."
            ),
            "suspect_commit": suspect,
            "suspect_reason": f"Touches {', '.join(diff.get('files', [])) or 'unknown files'}",
            "current_version": deploys.get("current_version"),
            "last_good_version": previous[0]["version"] if previous else None,
            "known_versions": [d["version"] for d in deploys.get("deploys", [])],
        }
        return AIMessage(content=_fence(findings))

    def _remediation_agent(self, task: str, payloads: dict[str, Any], final_only: bool, seen=None) -> AIMessage:
        service = _field(task, "SERVICE") or ""
        logs = _json_field(task, "LOG_FINDINGS") or {}
        code = _json_field(task, "CODE_FINDINGS") or {}
        retry = "GUARDRAIL_FEEDBACK:" in task and _field(task, "GUARDRAIL_FEEDBACK") != "none"
        category = logs.get("suspected_category")
        if category == "code_regression" and code.get("last_good_version"):
            target = code["last_good_version"]
            if self.bad_first_plan and not retry:
                target = "v0.0.0-does-not-exist"
            plan = {
                "action": "rollback",
                "service": service,
                "target_version": target,
                "confidence": 0.86,
                "root_cause": f"Regression from commit {code.get('suspect_commit')}: {logs.get('error_signature')}",
            }
        elif category == "capacity":
            plan = {
                "action": "scale_up",
                "service": service,
                "confidence": 0.72,
                "root_cause": "Traffic above baseline saturated CPU and the DB connection pool.",
            }
        else:
            plan = {
                "action": "no_action",
                "service": service,
                "confidence": 0.3,
                "root_cause": "Insufficient evidence to choose a safe action.",
            }
        plan["rca_markdown"] = (
            f"## Incident RCA: {service}\n\n"
            f"**Impact:** {logs.get('summary', 'n/a')}\n\n"
            f"**Root cause:** {plan['root_cause']}\n\n"
            f"**Evidence:**\n" + "\n".join(f"- `{e}`" for e in logs.get("evidence", [])) + "\n\n"
            f"**Proposed action:** {plan['action']}"
            + (f" to {plan.get('target_version')}" if plan.get("target_version") else "")
            + "\n\n**Follow-ups:** add a regression test, add a canary stage with error-rate gate."
        )
        return AIMessage(content=_fence(plan))
