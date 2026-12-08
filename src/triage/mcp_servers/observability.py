"""Observability MCP server: logs and metrics (stands in for Datadog / CloudWatch).

Run standalone:  python -m triage.mcp_servers.observability
"""

from __future__ import annotations

from typing import Literal

from mcp.server.mcpserver import MCPServer

from triage.mcp_servers._data import get_service, load_scenario

_LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}


def build_server() -> MCPServer:
    data = load_scenario()
    server = MCPServer(
        "observability",
        instructions="Read-only access to service logs and metrics.",
        version="0.1.0",
    )

    @server.tool()
    def query_logs(
        service: str,
        min_level: Literal["DEBUG", "INFO", "WARN", "ERROR"] = "WARN",
        limit: int = 20,
    ) -> dict:
        """Return recent log lines for a service at or above `min_level`, newest last."""
        svc = get_service(data, service)
        threshold = _LEVELS[min_level]
        lines = [line for line in svc["logs"] if _LEVELS[line["level"]] >= threshold]
        limit = max(1, min(limit, 200))
        return {"service": service, "count": len(lines[-limit:]), "lines": lines[-limit:]}

    @server.tool()
    def get_metrics(service: str) -> dict:
        """Return current golden-signal metrics for a service, with baselines where known."""
        svc = get_service(data, service)
        return {"service": service, "replicas": svc["replicas"], **svc["metrics"]}

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
