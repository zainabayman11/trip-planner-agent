"""Centralised configuration for the Trip Planner Agent.

WHY a dedicated config module?
- Twelve-Factor style: behaviour comes from the environment, never hard-coded.
- One place to read .env, pick the provider, and expose safety knobs (the
  iteration cap and HTTP timeout). Every other module imports from here, so
  there is a single source of truth and nothing reaches into os.environ ad hoc.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Read a local .env (if present) into the process environment. In CI or a fresh
# clone there is no .env, and that is fine — defaults below keep us runnable.
load_dotenv()


def _enable_truststore_if_available() -> None:
    """Make Python trust the OS certificate store, if truststore is installed.

    WHY: corporate proxies / antivirus suites (Avast, Zscaler, ...) intercept
    HTTPS and present their own root CA. Python's bundled `certifi` store does
    not know that CA, so requests fail with CERTIFICATE_VERIFY_FAILED. truststore
    delegates verification to the OS store, which *does* trust it. This is a
    no-op if truststore is missing, so the project still runs without it.
    """
    try:
        import truststore  # optional dependency

        truststore.inject_into_ssl()
    except Exception:  # pragma: no cover - environment-specific best-effort
        # Never let a TLS convenience tweak crash the app; plain certifi is fine
        # on most machines.
        pass


_enable_truststore_if_available()


# Provider defaults. Kept as named constants so the docs, .env.example and code
# can never drift apart. Gemini is the default provider (gemini-2.5-flash):
# strong tool-calling on a free tier. Groq stays available as an alternative,
# which is what keeps the design genuinely provider-agnostic.
DEFAULT_PROVIDER = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

# Allowed providers. "stub" is a first-class citizen: it is the keyless,
# offline-LLM mode used for demos and tests.
SUPPORTED_PROVIDERS = ("gemini", "groq", "stub")


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of configuration for one run.

    Frozen so a tool or node can't accidentally mutate shared settings mid-run.
    """

    provider: str
    groq_model: str
    gemini_model: str
    groq_api_key: str | None
    google_api_key: str | None
    max_tool_iterations: int
    http_timeout: int
    max_http_retries: int


def _int_env(name: str, default: int) -> int:
    """Read an int from the env, falling back to a default on missing/garbage.

    WHY defensive: an operator typo like MAX_TOOL_ITERATIONS=eight should not
    crash startup with a ValueError — we log nothing and use the safe default.
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_settings() -> Settings:
    """Build a Settings object from the current environment.

    This is a function (not a module-level constant) so tests can monkeypatch
    os.environ and call it again to get fresh settings.
    """
    provider = os.getenv("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. "
            f"Choose one of {SUPPORTED_PROVIDERS}."
        )

    return Settings(
        provider=provider,
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        google_api_key=os.getenv("GOOGLE_API_KEY") or None,
        # Hard cap on agent<->tools loops. A buggy/looping model is a cost and
        # latency risk in production, so we bound it. 8 is generous for a trip
        # (a handful of weather/currency/country lookups) but still finite.
        max_tool_iterations=_int_env("MAX_TOOL_ITERATIONS", 8),
        # Keep external calls from hanging forever; fail fast and return a clean
        # error string to the model instead.
        http_timeout=_int_env("HTTP_TIMEOUT", 15),
        # Transient errors (timeout, connection drop, 429/5xx) get this many
        # retries with exponential backoff before we give up. A flaky free API
        # shouldn't fail the whole plan on the first hiccup.
        max_http_retries=_int_env("MAX_HTTP_RETRIES", 2),
    )


# The system prompt lives in config because it is policy, not mechanics. It is
# the single most important Responsible-AI control in the project: it forbids
# inventing numbers and forces the model to ground every fact in a tool result.
SYSTEM_PROMPT = (
    "You are a travel planning assistant.\n"
    "Always reply in the SAME language the user wrote in: if they write in "
    "Arabic, answer in Arabic; if in English, answer in English. Mirror the "
    "user's language for the whole reply.\n"
    "Use the available tools to ground EVERY factual claim - weather, currency "
    "rates, and country facts must come from a tool call, never from memory.\n"
    "Never invent numbers. If a tool fails, say so honestly and continue with "
    "what you have; do not guess.\n"
    "If a tool reports that a place name is ambiguous (it matches several "
    "countries), ask the user which one they mean before relying on it - unless "
    "the trip context already makes the country obvious.\n"
    "Plan efficiently: call each tool at most once per distinct input.\n"
    "Only call the save_itinerary tool AFTER the user has explicitly confirmed "
    "they want to save the plan.\n"
    "Stay in scope: you ONLY help with planning trips. If the request is not "
    "about travel (e.g. writing code, solving math), politely decline and say "
    "what you can help with instead of using any tool."
)
