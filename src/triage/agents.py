"""Worker-agent runtime: a bounded tool-calling loop over MCP tools, plus validated structured output."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, ValidationError

from triage.tools import MCPToolGateway

M = TypeVar("M", bound=BaseModel)

_JSON_RULE = (
    "When you are done, reply with ONLY a JSON object inside a ```json fenced block that matches this "
    "JSON schema:\n{schema}"
)

PROMPTS = {
    "supervisor": (
        "ROLE: supervisor\n"
        "You are the incident commander for a production triage team. Pick the single next specialist:\n"
        "- log_agent: reads logs and metrics. Always first.\n"
        "- code_agent: inspects recent commits and deploys. Use it when the evidence points to a code or "
        "config change, or the cause is unknown.\n"
        "- remediation_agent: writes the RCA and proposes one remediation. Use it once the evidence is "
        "sufficient. Skip code_agent for pure capacity problems.\n"
        "Never pick an agent whose findings are already present."
    ),
    "log_agent": (
        "ROLE: log_agent\n"
        "You are an SRE investigating an alert. Use the tools to read logs and metrics for the alerting "
        "service. Compare metrics with their baselines. Identify the dominant error signature, when it "
        "started, and whether this looks like a code regression, capacity, dependency or config problem. "
        "Quote concrete log lines as evidence. Do not guess beyond the evidence."
    ),
    "code_agent": (
        "ROLE: code_agent\n"
        "You are a senior engineer correlating an incident with recent changes. Use the tools to read "
        "deploy history and recent commits, and read diffs of commits that could explain the error "
        "signature. Identify the suspect commit, the current version and the last known good version."
    ),
    "remediation_agent": (
        "ROLE: remediation_agent\n"
        "You are the remediation lead. From the findings, write a concise RCA in markdown and propose "
        "exactly one action: rollback (needs target_version from deploy history), restart, scale_up "
        "(optionally replicas), or no_action if evidence is insufficient. Prefer the least risky action "
        "that stops customer impact. A human approves before anything runs. Set confidence honestly."
    ),
}


@dataclass
class AgentRun:
    text: str = ""
    tool_calls: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    def add_usage(self, msg: AIMessage) -> None:
        usage = msg.usage_metadata or {}
        self.input_tokens += int(usage.get("input_tokens", 0))
        self.output_tokens += int(usage.get("output_tokens", 0))


def system_prompt(role: str, output_model: type[BaseModel]) -> str:
    schema = json.dumps(output_model.model_json_schema(), separators=(",", ":"))
    return f"{PROMPTS[role]}\n\n{_JSON_RULE.format(schema=schema)}"


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_model(text: str, model_cls: type[M]) -> M:
    """Pull a JSON object out of model text (fenced or bare) and validate it."""
    match = _FENCE.search(text)
    if match:
        candidate = match.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("No JSON object found in model output")
        candidate = text[start : end + 1]
    return model_cls.model_validate_json(candidate)


async def run_tool_agent(
    llm: BaseChatModel,
    gateway: MCPToolGateway,
    *,
    role: str,
    task: str,
    allowed_tools: list[str],
    output_model: type[M],
    max_steps: int = 6,
) -> tuple[M, AgentRun]:
    """ReAct-style loop: the model calls MCP tools until it answers, then the answer is validated.

    Guardrails: the model only sees its allowlisted tools; a call to anything else is answered with an
    error instead of executed; the loop is capped at `max_steps` model turns; invalid JSON gets one
    repair round before the error propagates to the graph.
    """
    run = AgentRun()
    messages: list[BaseMessage] = [
        SystemMessage(system_prompt(role, output_model)),
        HumanMessage(task),
    ]
    model = llm.bind_tools(gateway.schemas(allowed_tools)) if allowed_tools else llm

    final: AIMessage | None = None
    for _ in range(max_steps):
        ai = await model.ainvoke(messages)
        assert isinstance(ai, AIMessage)
        run.add_usage(ai)
        messages.append(ai)
        if not ai.tool_calls:
            final = ai
            break
        for call in ai.tool_calls:
            run.tool_calls.append(call["name"])
            if call["name"] not in allowed_tools:
                content, status = f"Tool '{call['name']}' is not permitted for {role}", "error"
            else:
                result = await gateway.call(call["name"], call["args"])
                content, status = result.content or "(empty)", ("success" if result.ok else "error")
            messages.append(ToolMessage(content=content, tool_call_id=call["id"], status=status))

    if final is None:  # step budget exhausted: ask for an answer from what was gathered
        messages.append(HumanMessage("Tool budget exhausted. Answer now from the evidence gathered."))
        final = await llm.ainvoke(messages)
        run.add_usage(final)
        messages.append(final)

    run.text = final.text
    try:
        return parse_model(run.text, output_model), run
    except (ValueError, ValidationError) as exc:
        messages.append(HumanMessage(f"Your answer did not validate: {exc}. Reply with only the corrected JSON block."))
        repaired = await llm.ainvoke(messages)
        run.add_usage(repaired)
        run.text = repaired.text
        return parse_model(run.text, output_model), run


async def ask_structured(llm: BaseChatModel, *, role: str, task: str, output_model: type[M]) -> tuple[M, AgentRun]:
    """Single structured call without tools (used by the supervisor)."""
    run = AgentRun()
    ai = await llm.ainvoke([SystemMessage(system_prompt(role, output_model)), HumanMessage(task)])
    run.add_usage(ai)
    run.text = ai.text
    return parse_model(run.text, output_model), run
