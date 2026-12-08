# Agentic Incident Triage

A multi-agent system that takes a production alert and carries it from the first webhook to an approved remediation:

- a **LangGraph supervisor** routes work to specialist agents in a cyclic, checkpointed state graph
- the agents read logs, metrics, commits and deploys through **MCP (Model Context Protocol) servers**
- a remediation agent writes an RCA and proposes one action, which passes **deterministic guardrails**
- the graph **pauses for human approval** (LangGraph `interrupt`) before anything touches production

It runs fully offline with a scripted model for CI and demos, and runs on **Claude (`claude-opus-5-5`)** through `langchain-anthropic` when `LLM_PROVIDER=anthropic`.

## Architecture

```mermaid
flowchart LR
    A[Alert webhook<br/>Prometheus / Sentry] -->|POST /alerts| API[FastAPI]
    API --> S{Supervisor}
    S -->|evidence missing| L[Log & Metrics agent]
    S -->|change suspected| C[Codebase agent]
    S -->|evidence sufficient| R[Remediation agent]
    L --> S
    C --> S
    R --> G[Guardrails]
    G -->|violations, retry with feedback| R
    G -->|no_action / retries exhausted| X[Escalate to human]
    G -->|passed| N[Slack: approval request]
    N --> H[[interrupt: human approval]]
    H -->|approved| E[Execute via MCP]
    H -->|rejected| Z[Closed]

    subgraph MCP servers
      O[(observability<br/>query_logs, get_metrics)]
      D[(devops<br/>commits, diffs, deploys,<br/>execute_remediation)]
    end
    L -.-> O
    C -.-> D
    R -.read only.-> D
    E -.-> D
```

| Component | File | Role |
| --- | --- | --- |
| State graph | `src/triage/graph.py` | Supervisor routing, worker nodes, guardrail loop, HITL interrupt, execution |
| Tool-calling loop | `src/triage/agents.py` | Bounded ReAct loop over MCP tools, per-agent tool allowlists, validated JSON output with one repair round |
| MCP client | `src/triage/tools.py` | Connects to several MCP servers (in-process or **stdio subprocesses**), routes tool calls, timeouts, retries, call log |
| MCP servers | `src/triage/mcp_servers/` | `observability` (logs, metrics) and `devops` (git, deploys, remediation) built on the MCP Python SDK 2.x |
| Guardrails | `src/triage/guardrails.py` | Action allowlist, blast-radius check, rollback-target validation, confidence threshold |
| Service and API | `src/triage/service.py`, `api.py` | One LangGraph thread per incident, alert de-duplication, approval endpoint |
| Offline model | `src/triage/fake_llm.py` | Deterministic test double that speaks the tool-calling protocol and reasons from real MCP results |

## Production safeguards

- **Least privilege per agent.** Each agent sees only its tools. The remediation agent is read-only; `execute_remediation` is callable only from the `execute` node, after approval. A call to a tool outside an agent's allowlist is answered with an error and never executed.
- **Human in the loop.** The graph stops on `interrupt()` and the checkpointer holds state until `POST /incidents/{id}/decision`. The MCP server itself refuses to remediate without a recorded approver.
- **Deterministic guardrails over LLM output.** Plans are checked against an allowlist, the alerting service only, versions that really exist in deploy history, and a minimum confidence. Violations go back to the agent as feedback, and the incident escalates after N attempts.
- **Deterministic fallbacks.** If the supervisor's route is malformed or skips a required step, a rule-based router takes over. If the model returns invalid JSON, it gets one repair round. If the model API fails, the incident escalates to a human instead of crashing.
- **Bounded loops.** The graph caps supervisor steps, tool-loop steps and replans, and sets LangGraph's `recursion_limit`.
- **Idempotent webhooks.** Duplicate alert deliveries map to the open incident by fingerprint.
- **Dry run by default** (`REMEDIATION_DRY_RUN=true`), with every execution written to an audit log (`AUDIT_LOG_PATH`).
- **Observability.** Every node appends a trace event with latency, tool calls and input/output tokens. Set `LANGSMITH_TRACING=true` for full LangSmith traces.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Offline demo (no API key): code regression -> rollback
python -m triage.cli examples/alert_checkout_5xx.json

# Capacity incident: supervisor skips the code agent and proposes scale-up
python -m triage.cli examples/alert_search_latency.json --approve
```

Sample run:

```
supervisor             11.9 ms  tokens in/out 294/24      tools -
                   -> log_agent: No evidence yet; start with logs and metrics.
log_agent              19.6 ms  tokens in/out 1072/199    tools query_logs,get_metrics
supervisor              3.0 ms  tokens in/out 428/27      tools -
                   -> code_agent: Error pattern suggests a change; correlate with deploys.
code_agent             18.5 ms  tokens in/out 2188/173    tools get_deploy_history,list_recent_commits,get_commit_diff
supervisor              3.7 ms  tokens in/out 504/27      tools -
                   -> remediation_agent: Evidence is sufficient to propose a remediation.
remediation_agent       4.7 ms  tokens in/out 601/231     tools -
validate_plan           0.1 ms  tokens in/out 0/0         tools -
                   passed
request_approval        0.0 ms  tokens in/out 0/0         tools -
human_approval          0.1 ms  tokens in/out 0/0         tools -
                   oncall@example.com: True
execute                 2.7 ms  tokens in/out 0/0         tools -
                   resolved
Final status: resolved   ->  argocd app rollback checkout-api --revision v1.41.3 (dry run)
```

### With Claude

```bash
export ANTHROPIC_API_KEY=...          # or: ant auth login
export LLM_PROVIDER=anthropic         # model defaults to claude-opus-5-5, effort=high
python -m triage.cli examples/alert_checkout_5xx.json
```

### As a service

```bash
uvicorn triage.api:app --port 8080
curl -X POST localhost:8080/alerts -H 'content-type: application/json' -d @examples/alert_checkout_5xx.json
# {"incident_id":"INC-1A2B3C4D","created":true}
curl localhost:8080/incidents/INC-1A2B3C4D                      # status, findings, plan, trace
curl -X POST localhost:8080/incidents/INC-1A2B3C4D/decision \
     -H 'content-type: application/json' -d '{"approved": true, "approver": "sre@example.com"}'
```

### Docker

```bash
docker build -t agentic-incident-triage .
docker run -p 8080:8080 -e LLM_PROVIDER=anthropic -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY agentic-incident-triage
```

In the container the MCP servers run as separate stdio processes (`MCP_TRANSPORT=stdio`), the same way you would run third-party MCP servers.

### Run an MCP server on its own

```bash
python -m triage.mcp_servers.observability   # stdio MCP server; plug into any MCP client (Claude Desktop, Claude Code, ...)
python -m triage.mcp_servers.devops
```

## Tests

```bash
pytest -q          # 34 tests, offline; the live Claude test runs only when ANTHROPIC_API_KEY is set
ruff check . && ruff format --check .
```

The suite covers:

- **MCP servers** through real MCP client sessions, both in-process and over stdio subprocesses: schemas, filtering, tool errors, the approver requirement, rollback validation, state mutation and the audit log.
- **Agent loop:** tool calling, blocked tools, step budget, JSON repair.
- **Guardrails:** each rule.
- **Graph, end to end:** approve, reject, capacity routing, guardrail replan, escalation after retries, invalid and unparseable supervisor output, model outage, duplicate alerts, double approval.
- **HTTP API:** webhook to approval, 404/409/422.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `fake` | `fake` (offline) or `anthropic` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model id |
| `ANTHROPIC_EFFORT` | `high` | `low` / `medium` / `high` / `xhigh` / `max` |
| `MCP_TRANSPORT` | `inproc` | `inproc` or `stdio` (servers as subprocesses) |
| `REMEDIATION_DRY_RUN` | `true` | Plan commands without changing state |
| `SLACK_WEBHOOK_URL` | unset | Approval requests go to Slack; otherwise to the log |
| `AUDIT_LOG_PATH` | unset | JSONL audit log of remediation calls |
| `TRIAGE_SCENARIO_PATH` | bundled | JSON file backing the simulated MCP servers |

## Moving to real infrastructure

The simulated servers read `src/triage/mcp_servers/data/scenario.json`. To use real systems, replace a server's tool bodies with Datadog/CloudWatch, GitHub and Argo CD API calls, or point `MCPToolGateway` at existing MCP servers. The graph, guardrails and agents need no changes. For multi-replica deployments, swap `InMemorySaver` for `PostgresSaver` (`langgraph-checkpoint-postgres`) so any replica can resume an approval.

## License

MIT
