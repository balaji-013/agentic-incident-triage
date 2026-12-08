import pytest
from pydantic import BaseModel

from triage.agents import parse_model, run_tool_agent
from triage.fake_llm import ScriptedIncidentLLM
from triage.models import LogFindings
from triage.tools import MCPToolGateway


class Thing(BaseModel):
    a: int


def test_parse_fenced_json():
    assert parse_model('blah\n```json\n{"a": 1}\n```\nmore', Thing).a == 1


def test_parse_bare_json():
    assert parse_model('Result: {"a": 2}', Thing).a == 2


def test_parse_rejects_missing_json():
    with pytest.raises(ValueError):
        parse_model("no json here", Thing)


async def test_tool_loop_calls_mcp_tools_and_validates_output():
    llm = ScriptedIncidentLLM()
    async with MCPToolGateway() as gw:
        findings, run = await run_tool_agent(
            llm,
            gw,
            role="log_agent",
            task="SERVICE: checkout-api\n",
            allowed_tools=["query_logs", "get_metrics"],
            output_model=LogFindings,
        )
    assert run.tool_calls == ["query_logs", "get_metrics"]
    assert findings.suspected_category == "code_regression"
    assert "KeyError: 'currency'" in findings.error_signature
    assert run.input_tokens > 0 and run.output_tokens > 0


async def test_disallowed_tool_call_is_not_executed_and_loop_is_bounded():
    """The model keeps asking for a tool outside its allowlist: each request gets an error result,
    the tool never runs, and the step budget stops the loop."""
    llm = ScriptedIncidentLLM()
    async with MCPToolGateway() as gw:
        # log_agent's script calls query_logs + get_metrics, but only get_metrics is allowed here.
        findings, run = await run_tool_agent(
            llm,
            gw,
            role="log_agent",
            task="SERVICE: checkout-api\n",
            allowed_tools=["get_metrics"],
            output_model=LogFindings,
            max_steps=3,
        )
        executed = [c["tool"] for c in gw.call_log]
    assert "query_logs" in run.tool_calls
    assert "query_logs" not in executed
    assert executed == ["get_metrics"] * 3
    assert findings.error_signature is None  # no log evidence reached the model


async def test_malformed_output_gets_one_repair_round():
    llm = ScriptedIncidentLLM(malformed_once=True)
    async with MCPToolGateway() as gw:
        findings, _ = await run_tool_agent(
            llm,
            gw,
            role="log_agent",
            task="SERVICE: search-api\n",
            allowed_tools=["query_logs", "get_metrics"],
            output_model=LogFindings,
        )
    assert findings.suspected_category == "capacity"
