"""The MCP servers, exercised through a real MCP client session (in-process and over stdio)."""

from __future__ import annotations

import pytest
from mcp import Client

from triage.mcp_servers import devops, observability
from triage.tools import MCPToolGateway


async def test_observability_tools_listed_with_schemas():
    async with Client(observability.build_server()) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"query_logs", "get_metrics"}
    assert "service" in tools["query_logs"].input_schema["required"]


async def test_query_logs_filters_by_level():
    async with Client(observability.build_server()) as client:
        res = await client.call_tool("query_logs", {"service": "checkout-api", "min_level": "ERROR"})
    assert not res.is_error
    assert "KeyError: 'currency'" in res.content[0].text
    assert "rolled out" not in res.content[0].text  # INFO line filtered out


async def test_unknown_service_is_a_tool_error_with_message():
    async with Client(observability.build_server()) as client:
        res = await client.call_tool("get_metrics", {"service": "nope"})
    assert res.is_error
    assert "Unknown service 'nope'" in res.content[0].text


async def test_remediation_refuses_without_approver():
    async with Client(devops.build_server()) as client:
        res = await client.call_tool(
            "execute_remediation", {"action": "restart", "service": "checkout-api", "approved_by": ""}
        )
    assert res.is_error
    assert "approver" in res.content[0].text


async def test_rollback_rejects_unknown_or_current_version():
    async with Client(devops.build_server()) as client:
        bad = await client.call_tool(
            "execute_remediation",
            {"action": "rollback", "service": "checkout-api", "target_version": "v1.42.0", "approved_by": "x"},
        )
        good = await client.call_tool(
            "execute_remediation",
            {"action": "rollback", "service": "checkout-api", "target_version": "v1.41.3", "approved_by": "x"},
        )
    assert bad.is_error
    assert not good.is_error and "argocd app rollback checkout-api --revision v1.41.3" in good.content[0].text


async def test_non_dry_run_mutates_state_and_writes_audit_log(tmp_path, monkeypatch):
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("AUDIT_LOG_PATH", str(audit))
    async with Client(devops.build_server()) as client:
        await client.call_tool(
            "execute_remediation",
            {
                "action": "rollback",
                "service": "checkout-api",
                "target_version": "v1.41.3",
                "approved_by": "sre",
                "dry_run": False,
                "incident_id": "INC-1",
            },
        )
        hist = await client.call_tool("get_deploy_history", {"service": "checkout-api"})
    assert '"current_version": "v1.41.3"' in hist.content[0].text
    assert '"incident_id": "INC-1"' in audit.read_text()


async def test_gateway_routes_tools_across_servers():
    async with MCPToolGateway("inproc") as gw:
        assert {"query_logs", "get_deploy_history", "execute_remediation"} <= set(gw.tool_names)
        res = await gw.call("get_deploy_history", {"service": "search-api"})
        unknown = await gw.call("rm_rf", {})
        with pytest.raises(KeyError):
            gw.schemas(["not_a_tool"])
    assert res.ok and res.data["current_version"] == "v3.8.1"
    assert not unknown.ok
    assert gw.call_log[0]["tool"] == "get_deploy_history"


async def test_gateway_over_stdio_subprocess():
    """Same tools, but each MCP server runs as a separate process over stdio."""
    async with MCPToolGateway("stdio", timeout_s=30) as gw:
        res = await gw.call("get_metrics", {"service": "checkout-api"})
    assert res.ok and res.data["error_rate_pct"] == 18.4
