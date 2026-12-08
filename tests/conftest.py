from __future__ import annotations

import pytest

from triage.config import Settings
from triage.fake_llm import ScriptedIncidentLLM
from triage.models import Alert
from triage.notifier import MemoryNotifier
from triage.service import IncidentService


def make_alert(service: str = "checkout-api", **overrides) -> Alert:
    data = {
        "source": "prometheus",
        "alert_name": "HighErrorRate",
        "service": service,
        "severity": "critical",
        "summary": f"alert on {service}",
        "labels": {"env": "prod"},
    }
    data.update(overrides)
    return Alert.model_validate(data)


@pytest.fixture
def settings() -> Settings:
    return Settings(llm_provider="fake", mcp_transport="inproc", remediation_dry_run=True)


@pytest.fixture
def notifier() -> MemoryNotifier:
    return MemoryNotifier()


@pytest.fixture
def make_service(settings, notifier):
    """Build an IncidentService with a configurable scripted LLM."""

    def _make(llm: ScriptedIncidentLLM | None = None, **setting_overrides) -> IncidentService:
        s = Settings(**{**settings.__dict__, **setting_overrides})
        return IncidentService(s, llm=llm or ScriptedIncidentLLM(), notifier=notifier)

    return _make
