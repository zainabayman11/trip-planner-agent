"""Tests for configuration loading and the Responsible-AI system prompt.

Config is the single source of truth for provider/model/safety knobs, so it is
worth pinning its behaviour: correct defaults, env overrides, validation of bad
input, and that the system prompt actually encodes our anti-hallucination policy.
"""

from __future__ import annotations

import pytest

from trip_agent.config import (
    DEFAULT_GEMINI_MODEL,
    SYSTEM_PROMPT,
    get_settings,
)


def test_default_provider_is_gemini(monkeypatch):
    # Clear anything the shell/.env might have set so we test the real default.
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = get_settings()
    assert settings.provider == "gemini"
    assert settings.gemini_model == DEFAULT_GEMINI_MODEL


def test_provider_override_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    assert get_settings().provider == "stub"


def test_provider_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "GEMINI")
    assert get_settings().provider == "gemini"


def test_unsupported_provider_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gpt5")
    with pytest.raises(ValueError):
        get_settings()


def test_iteration_cap_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("MAX_TOOL_ITERATIONS", raising=False)
    assert get_settings().max_tool_iterations == 8  # default

    monkeypatch.setenv("MAX_TOOL_ITERATIONS", "3")
    assert get_settings().max_tool_iterations == 3


def test_garbage_int_env_falls_back_to_default(monkeypatch):
    # A typo like MAX_TOOL_ITERATIONS=eight must not crash startup.
    monkeypatch.setenv("MAX_TOOL_ITERATIONS", "eight")
    assert get_settings().max_tool_iterations == 8


def test_settings_is_immutable(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    settings = get_settings()
    with pytest.raises(Exception):
        settings.provider = "stub"  # frozen dataclass -> cannot mutate


def test_system_prompt_encodes_grounding_policy():
    # The prompt is our main anti-hallucination control; assert it says so.
    low = SYSTEM_PROMPT.lower()
    assert "never invent" in low
    assert "tool" in low
    assert "confirm" in low  # save only after the user confirms


def test_system_prompt_mirrors_user_language():
    # The agent must answer in the user's language (Arabic -> Arabic, etc.).
    low = SYSTEM_PROMPT.lower()
    assert "same language" in low
    assert "arabic" in low and "english" in low


def test_system_prompt_handles_ambiguous_place():
    # When a tool says a city is ambiguous, the agent should ask which one.
    assert "ambiguous" in SYSTEM_PROMPT.lower()
