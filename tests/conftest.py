"""Shared pytest fixtures and HTTP fakes.

Two jobs:
1. Keep tests hermetic — clear the tools cache and reset the approval gate
   between tests so no state leaks from one case to the next.
2. Provide a tiny fake `requests.get` so tools can be tested with canned JSON,
   with NO network and NO API key (a hard requirement for this suite).
"""

from __future__ import annotations

import os

# Keep the suite hermetic: never phone home to LangSmith during tests, even if
# .env has LANGSMITH_TRACING=true. We set this BEFORE importing the package —
# config.py calls load_dotenv(override=False), so these values win — so the
# tracer never tries to upload spans (which otherwise hangs/retries on the
# network and adds noise to the run).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import pytest  # noqa: E402

from trip_agent import tools as tools_module  # noqa: E402


# --------------------------------------------------------------------------- #
# Isolation fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _reset_tool_state(monkeypatch):
    """Run before AND after every test to guarantee a clean slate."""
    tools_module.clear_cache()
    tools_module.set_approval_gate(lambda summary: True)  # default: auto-approve
    # Make retry backoff instant so tests that exercise the retry path stay fast.
    monkeypatch.setattr(tools_module.time, "sleep", lambda *a, **k: None)
    yield
    tools_module.clear_cache()
    tools_module.set_approval_gate(lambda summary: True)


# --------------------------------------------------------------------------- #
# Fake HTTP layer
# --------------------------------------------------------------------------- #
class FakeResponse:
    """Minimal stand-in for requests.Response covering what _get_json uses."""

    def __init__(self, json_data, status_code: int = 200, json_exc: Exception | None = None):
        self._json_data = json_data
        self.status_code = status_code
        self._json_exc = json_exc

    def raise_for_status(self):
        # Mimic requests: 4xx/5xx raise HTTPError.
        if self.status_code >= 400:
            import requests

            raise requests.exceptions.HTTPError(f"{self.status_code} error")

    def json(self):
        if self._json_exc is not None:
            raise self._json_exc
        return self._json_data


def make_fake_get(routes: dict[str, object], call_log: list | None = None):
    """Build a fake requests.get that returns canned data by URL substring.

    Args:
        routes: maps a URL substring -> either a FakeResponse, a dict/list (wrapped
            in a 200 FakeResponse), or an Exception (raised, simulating a network
            failure).
        call_log: optional list that each call's URL is appended to, so tests can
            assert on call counts (e.g. that caching prevents duplicate calls).
    """

    def fake_get(url, params=None, timeout=None, headers=None):
        if call_log is not None:
            # Log (url, params) so tests can assert on call counts AND the exact
            # query parameters a tool sent.
            call_log.append((url, dict(params or {})))
        for needle, value in routes.items():
            if needle in url:
                if isinstance(value, Exception):
                    raise value
                if isinstance(value, FakeResponse):
                    return value
                return FakeResponse(value)
        raise AssertionError(f"Unexpected URL in test: {url}")

    return fake_get


@pytest.fixture
def patch_get(monkeypatch):
    """Return a helper that installs a fake requests.get for given routes."""

    def _install(routes: dict[str, object], call_log: list | None = None):
        monkeypatch.setattr(
            tools_module.requests, "get", make_fake_get(routes, call_log)
        )

    return _install
