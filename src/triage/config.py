"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "fake"  # "fake" (offline, scripted) or "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: str = "high"
    mcp_transport: str = "inproc"  # "inproc" or "stdio"
    remediation_dry_run: bool = True
    slack_webhook_url: str | None = None
    max_supervisor_steps: int = 8
    max_agent_tool_steps: int = 6
    max_plan_attempts: int = 2
    min_confidence_for_action: float = 0.5
    allowed_actions: tuple[str, ...] = field(default=("rollback", "restart", "scale_up"))

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm_provider=os.environ.get("LLM_PROVIDER", "fake").lower(),
            anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
            anthropic_effort=os.environ.get("ANTHROPIC_EFFORT", "high"),
            mcp_transport=os.environ.get("MCP_TRANSPORT", "inproc").lower(),
            remediation_dry_run=_bool("REMEDIATION_DRY_RUN", True),
            slack_webhook_url=os.environ.get("SLACK_WEBHOOK_URL") or None,
        )
