"""LLM factory: Claude via langchain-anthropic, or the offline scripted double."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from triage.config import Settings


def build_llm(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "fake":
        from triage.fake_llm import ScriptedIncidentLLM

        return ScriptedIncidentLLM()

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Claude Opus 5.5 always thinks adaptively; `effort` is the depth/cost control.
        # Server-side fallbacks re-route a safety-classifier refusal instead of failing the run.
        return ChatAnthropic(
            model=settings.anthropic_model,
            max_tokens=16000,
            max_retries=3,
            output_config={"effort": settings.anthropic_effort},
            betas=["server-side-fallback-2026-07-01"],
            model_kwargs={"fallbacks": "default"},
        )

    raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (expected 'fake' or 'anthropic')")
