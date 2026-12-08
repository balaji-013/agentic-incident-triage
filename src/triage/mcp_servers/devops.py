"""DevOps MCP server: git history, deploys and remediation actions (stands in for GitHub + Argo CD).

Run standalone:  python -m triage.mcp_servers.devops
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from triage.mcp_servers._data import get_service, load_scenario


def build_server() -> MCPServer:
    data = load_scenario()
    server = MCPServer(
        "devops",
        instructions="Git history, deployment history and guarded remediation actions.",
        version="0.1.0",
    )

    @server.tool()
    def list_recent_commits(service: str, limit: int = 5) -> dict:
        """List the most recent commits for a service (newest first), without diffs."""
        svc = get_service(data, service)
        commits = [{k: v for k, v in c.items() if k != "diff"} for c in svc["commits"][: max(1, limit)]]
        return {"service": service, "commits": commits}

    @server.tool()
    def get_commit_diff(service: str, sha: str) -> dict:
        """Return the unified diff of one commit."""
        svc = get_service(data, service)
        for commit in svc["commits"]:
            if commit["sha"] == sha:
                return {"sha": sha, "files": commit["files"], "diff": commit["diff"]}
        raise ToolError(f"Commit {sha} not found for {service}")

    @server.tool()
    def get_deploy_history(service: str, limit: int = 5) -> dict:
        """Return recent deployments (newest first) and the version currently serving traffic."""
        svc = get_service(data, service)
        return {
            "service": service,
            "current_version": svc["current_version"],
            "deploys": svc["deploys"][: max(1, limit)],
        }

    @server.tool()
    def execute_remediation(
        action: Literal["rollback", "restart", "scale_up"],
        service: str,
        target_version: str | None = None,
        replicas: int | None = None,
        dry_run: bool = True,
        approved_by: str = "",
        incident_id: str = "",
    ) -> dict:
        """Execute an approved remediation. Refuses without an approver. dry_run only plans the change."""
        svc = get_service(data, service)
        if not approved_by:
            raise ToolError("Refusing to remediate without a recorded human approver")

        if action == "rollback":
            versions = {d["version"] for d in svc["deploys"]}
            if target_version not in versions or target_version == svc["current_version"]:
                raise ToolError(f"Invalid rollback target {target_version!r} for {service}")
            command = f"argocd app rollback {service} --revision {target_version}"
        elif action == "restart":
            command = f"kubectl rollout restart deployment/{service}"
        else:
            new_replicas = replicas or svc["replicas"] * 2
            if new_replicas > svc["replicas"] * 3:
                raise ToolError("Scale-up capped at 3x current replicas")
            command = f"kubectl scale deployment/{service} --replicas={new_replicas}"

        if not dry_run:
            if action == "rollback":
                svc["current_version"] = target_version
            elif action == "scale_up":
                svc["replicas"] = new_replicas

        record = {
            "ts": datetime.now(UTC).isoformat(),
            "incident_id": incident_id,
            "action": action,
            "service": service,
            "command": command,
            "dry_run": dry_run,
            "approved_by": approved_by,
        }
        audit_path = os.environ.get("AUDIT_LOG_PATH")
        if audit_path:
            with open(audit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return {"status": "planned" if dry_run else "executed", **record}

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
