"""MCP client side: connect to several MCP servers and expose their tools to the agents.

The gateway is the only place agents touch the outside world, which gives one choke point for
per-agent tool allowlists, timeouts, retries and audit of every call.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import Client, StdioServerParameters

from triage.mcp_servers import devops, observability

log = logging.getLogger(__name__)

SERVER_MODULES = {
    "observability": observability,
    "devops": devops,
}


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: str
    data: Any = None


class MCPToolGateway:
    """Owns MCP client sessions and routes tool calls to the server that provides each tool."""

    def __init__(self, transport: str = "inproc", *, timeout_s: float = 20.0, retries: int = 2) -> None:
        if transport not in {"inproc", "stdio"}:
            raise ValueError("transport must be 'inproc' or 'stdio'")
        self.transport = transport
        self.timeout_s = timeout_s
        self.retries = retries
        self._stack = AsyncExitStack()
        self._clients: dict[str, Client] = {}
        self._tool_server: dict[str, str] = {}
        self._schemas: dict[str, dict[str, Any]] = {}
        self.call_log: list[dict[str, Any]] = []

    async def __aenter__(self) -> MCPToolGateway:
        try:
            for name, module in SERVER_MODULES.items():
                if self.transport == "inproc":
                    target: Any = module.build_server()
                else:
                    target = StdioServerParameters(
                        command=sys.executable,
                        args=["-m", module.__name__],
                        env={**os.environ},
                    )
                client = await self._stack.enter_async_context(Client(target))
                self._clients[name] = client
                listing = await client.list_tools()
                for tool in listing.tools:
                    if tool.name in self._tool_server:
                        raise RuntimeError(f"Duplicate tool name '{tool.name}' across MCP servers")
                    self._tool_server[tool.name] = name
                    self._schemas[tool.name] = {
                        "name": tool.name,
                        "description": tool.description or "",
                        "input_schema": tool.input_schema,
                    }
        except BaseException:
            await self._stack.aclose()
            raise
        log.info("MCP gateway ready (%s): %s", self.transport, sorted(self._tool_server))
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._stack.aclose()

    @property
    def tool_names(self) -> list[str]:
        return sorted(self._tool_server)

    def schemas(self, allowed: list[str]) -> list[dict[str, Any]]:
        """Anthropic-format tool definitions for the allowed subset."""
        missing = [n for n in allowed if n not in self._schemas]
        if missing:
            raise KeyError(f"Unknown tools requested: {missing}")
        return [self._schemas[n] for n in allowed]

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        server = self._tool_server.get(name)
        if server is None:
            return ToolResult(name, False, f"Unknown tool '{name}'")
        client = self._clients[server]

        last_error = ""
        for attempt in range(self.retries + 1):
            try:
                result = await asyncio.wait_for(client.call_tool(name, arguments), self.timeout_s)
            except (TimeoutError, ConnectionError, OSError) as exc:  # transient: retry with backoff
                last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(0.2 * 2**attempt)
                continue
            text = "\n".join(getattr(block, "text", "") for block in result.content).strip()
            data: Any = None
            try:
                data = json.loads(text) if text else None
            except json.JSONDecodeError:
                data = None
            outcome = ToolResult(name, not result.is_error, text, data)
            self.call_log.append({"tool": name, "args": arguments, "ok": outcome.ok})
            return outcome

        self.call_log.append({"tool": name, "args": arguments, "ok": False})
        return ToolResult(name, False, f"Tool '{name}' failed after {self.retries + 1} attempts: {last_error}")
