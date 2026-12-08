"""Optional smoke test against the real Claude API. Skipped unless ANTHROPIC_API_KEY is set."""

import os

import pytest

from triage.config import Settings
from triage.llm import build_llm
from triage.service import IncidentService

from .conftest import make_alert

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"),
]


async def test_claude_triages_checkout_regression(notifier):
    settings = Settings(llm_provider="anthropic")
    async with IncidentService(settings, llm=build_llm(settings), notifier=notifier) as svc:
        alert = make_alert("checkout-api")
        iid, _ = await svc.open_incident(alert)
        state = await svc.run(iid, alert)
    assert state["status"] in {"awaiting_approval", "needs_investigation", "escalated"}
    if state["status"] == "awaiting_approval":
        assert state["plan"]["service"] == "checkout-api"
