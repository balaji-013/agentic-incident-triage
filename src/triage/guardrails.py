"""Deterministic checks applied to every LLM-proposed remediation before a human ever sees it."""

from __future__ import annotations

from triage.config import Settings
from triage.models import CodeFindings, RemediationPlan


def validate_plan(
    plan: RemediationPlan,
    *,
    alert_service: str,
    code_findings: CodeFindings | None,
    settings: Settings,
) -> list[str]:
    """Return a list of violations; an empty list means the plan may go to human approval."""
    errors: list[str] = []

    if plan.action == "no_action":
        return errors

    if plan.action not in settings.allowed_actions:
        errors.append(f"Action '{plan.action}' is not in the allowlist {list(settings.allowed_actions)}")

    if plan.service != alert_service:
        errors.append(
            f"Plan targets '{plan.service}' but the alert is for '{alert_service}'; "
            "cross-service remediation is not allowed"
        )

    if plan.action == "rollback":
        known = set(code_findings.known_versions) if code_findings else set()
        current = code_findings.current_version if code_findings else None
        if not plan.target_version:
            errors.append("Rollback requires target_version")
        elif known and plan.target_version not in known:
            errors.append(f"target_version {plan.target_version} is not in deploy history {sorted(known)}")
        elif plan.target_version == current:
            errors.append(f"target_version {plan.target_version} is already the current version")

    if plan.action == "scale_up" and plan.replicas is not None and plan.replicas <= 0:
        errors.append("replicas must be positive")

    if plan.confidence < settings.min_confidence_for_action:
        errors.append(
            f"Confidence {plan.confidence:.2f} is below {settings.min_confidence_for_action:.2f}; "
            "gather more evidence or propose no_action"
        )

    return errors
