"""Where humans hear about incidents: Slack incoming webhook, or the log when Slack isn't configured."""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

log = logging.getLogger(__name__)


class Notifier(Protocol):
    async def send(self, text: str) -> None: ...


class LogNotifier:
    async def send(self, text: str) -> None:
        log.warning("NOTIFY\n%s", text)


class MemoryNotifier:
    """Collects messages; used by tests."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send(self, text: str) -> None:
        self.messages.append(text)


class SlackNotifier:
    def __init__(self, webhook_url: str, timeout_s: float = 5.0) -> None:
        self.webhook_url = webhook_url
        self.timeout_s = timeout_s

    async def send(self, text: str) -> None:
        # A failed notification must never fail the incident workflow.
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.webhook_url, json={"text": text})
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            log.error("Slack notification failed: %s", exc)


def build_notifier(webhook_url: str | None) -> Notifier:
    return SlackNotifier(webhook_url) if webhook_url else LogNotifier()
