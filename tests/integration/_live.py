"""Shared live-engine builders for the live integration suites.

Only the three providers the project has credit for are offered; Gemini is
deliberately absent. ``build_engine`` skips the calling test unless the live
gate is on and the provider's key is set.
"""

from __future__ import annotations

import os

import pytest

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

from atomic_agentic.llm import AnthropicEngine, LLMEngine, MistralEngine, OpenAIEngine

PROVIDERS = ("openai", "anthropic", "mistral")  # never gemini: limited credit

_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}


def build_engine(provider: str) -> LLMEngine:
    """Return the provider's engine, or skip the test when the gate or key is missing."""
    if load_dotenv is not None:
        load_dotenv()
    if os.getenv("AA_RUN_LIVE_LLM_TESTS") != "1":
        pytest.skip("Set AA_RUN_LIVE_LLM_TESTS=1 to run live LLM integration tests.")
    if not os.getenv(_KEY_ENV[provider]):
        pytest.skip(f"{_KEY_ENV[provider]} is not set.")
    if provider == "openai":
        return OpenAIEngine(model=os.getenv("AA_TEST_OPENAI_MODEL", "gpt-4o-mini"))
    if provider == "anthropic":
        return AnthropicEngine(model=os.getenv("AA_TEST_ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"))
    return MistralEngine(model=os.getenv("AA_TEST_MISTRAL_MODEL", "mistral-small-latest"))
