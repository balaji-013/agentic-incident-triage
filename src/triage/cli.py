"""Run one alert end to end in the terminal.

python -m triage.cli examples/alert_checkout_5xx.json            # asks you to approve
python -m triage.cli examples/alert_checkout_5xx.json --approve  # non-interactive
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from triage.config import Settings
from triage.models import Alert, Approval
from triage.notifier import MemoryNotifier
from triage.service import IncidentService


def _print_trace(state: dict) -> None:
    print("\n--- trace ---")
    for ev in state.get("trace", []):
        tools = ",".join(ev.get("tool_calls", [])) or "-"
        tokens = f"{ev.get('input_tokens', 0)}/{ev.get('output_tokens', 0)}"
        print(f"{ev['node']:<18} {ev['duration_ms']:>8.1f} ms  tokens in/out {tokens:<11} tools {tools}")
        if ev.get("note"):
            print(f"{'':<18} {ev['note']}")


async def _main(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if args.provider:
        settings = Settings(**{**settings.__dict__, "llm_provider": args.provider})
    alert = Alert.model_validate_json(args.alert_json)
    notifier = MemoryNotifier()

    async with IncidentService(settings, notifier=notifier) as service:
        incident_id, _ = await service.open_incident(alert)
        print(f"Opened {incident_id} for {alert.service} ({alert.alert_name}) using LLM={settings.llm_provider}")
        state = await service.run(incident_id, alert)

        if state["status"] == "awaiting_approval":
            plan = state["plan"]
            print("\n" + plan["rca_markdown"])
            if args.approve or args.reject:
                approved = bool(args.approve)
            else:
                answer = await asyncio.to_thread(input, f"\nApprove {plan['action']} on {plan['service']}? [y/N] ")
                approved = answer.strip().lower() in {"y", "yes"}
            state = await service.decide(
                incident_id, Approval(approved=approved, approver=args.approver, comment="via CLI")
            )

        _print_trace(state)
        print("\n--- notifications ---")
        for msg in notifier.messages:
            print(msg.splitlines()[0])
        print(f"\nFinal status: {state['status']}")
        if state.get("execution"):
            print(json.dumps(state["execution"], indent=2))
        if state.get("error"):
            print(f"Error: {state['error']}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic incident triage")
    parser.add_argument("alert", help="Path to an alert JSON file")
    parser.add_argument("--provider", choices=["fake", "anthropic"], help="Override LLM_PROVIDER")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--approve", action="store_true")
    group.add_argument("--reject", action="store_true")
    parser.add_argument("--approver", default="oncall@example.com")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    args.alert_json = Path(args.alert).read_text(encoding="utf-8")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    raise SystemExit(asyncio.run(_main(args)))


if __name__ == "__main__":
    main()
