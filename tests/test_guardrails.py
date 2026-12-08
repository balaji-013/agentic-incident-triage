from triage.config import Settings
from triage.guardrails import validate_plan
from triage.models import CodeFindings, RemediationPlan

SETTINGS = Settings()
CODE = CodeFindings(summary="x", current_version="v2", last_good_version="v1", known_versions=["v2", "v1", "v0"])


def plan(**kw) -> RemediationPlan:
    base = dict(action="rollback", service="api", target_version="v1", confidence=0.9, root_cause="r", rca_markdown="m")
    base.update(kw)
    return RemediationPlan(**base)


def check(p: RemediationPlan, code=CODE):
    return validate_plan(p, alert_service="api", code_findings=code, settings=SETTINGS)


def test_valid_rollback_passes():
    assert check(plan()) == []


def test_cross_service_blocked():
    assert any("cross-service" in e for e in check(plan(service="payments")))


def test_rollback_to_unknown_version_blocked():
    assert any("not in deploy history" in e for e in check(plan(target_version="v9")))


def test_rollback_to_current_version_blocked():
    assert any("already the current" in e for e in check(plan(target_version="v2")))


def test_rollback_without_target_blocked():
    assert any("requires target_version" in e for e in check(plan(target_version=None)))


def test_low_confidence_blocked():
    assert any("Confidence" in e for e in check(plan(confidence=0.2)))


def test_action_outside_allowlist_blocked():
    strict = Settings(allowed_actions=("restart",))
    errs = validate_plan(plan(), alert_service="api", code_findings=CODE, settings=strict)
    assert any("allowlist" in e for e in errs)


def test_no_action_always_passes():
    assert check(plan(action="no_action", target_version=None, confidence=0.1)) == []
