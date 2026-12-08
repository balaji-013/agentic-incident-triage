"""Scenario data that backs the simulated MCP servers.

In a real deployment these servers would wrap Datadog/CloudWatch, GitHub and Argo CD.
The data source is a JSON file so the whole system runs offline and deterministically.
"""

from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from importlib import resources
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError


@lru_cache(maxsize=4)
def _load(path: str | None) -> dict[str, Any]:
    if path:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    text = resources.files("triage.mcp_servers").joinpath("data/scenario.json").read_text("utf-8")
    return json.loads(text)


def load_scenario() -> dict[str, Any]:
    """Return a fresh, mutable copy of the scenario (servers mutate it, e.g. on rollback)."""
    return copy.deepcopy(_load(os.environ.get("TRIAGE_SCENARIO_PATH")))


def get_service(data: dict[str, Any], service: str) -> dict[str, Any]:
    try:
        return data["services"][service]
    except KeyError:
        known = ", ".join(sorted(data["services"]))
        raise ToolError(f"Unknown service '{service}'. Known services: {known}") from None
