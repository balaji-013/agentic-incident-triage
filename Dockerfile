FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home --uid 10001 triage

USER triage
ENV LLM_PROVIDER=fake MCP_TRANSPORT=stdio REMEDIATION_DRY_RUN=true
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8080/healthz'); sys.exit(0)"
CMD ["uvicorn", "triage.api:app", "--host", "0.0.0.0", "--port", "8080"]
