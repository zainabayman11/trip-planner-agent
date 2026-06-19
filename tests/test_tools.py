"""Unit tests for the tool layer.

Strategy: every external call is mocked with canned JSON (see conftest's
patch_get), so these tests are fast, deterministic, and need NO network/key.
We assert two things for each tool: (1) it parses a good response correctly,
and (2) it degrades to a clean error STRING (never an exception) on failure —
because a tool that raises would crash the agent graph.

Tools are invoked through their public `.invoke({...})` interface, exactly as
LangGraph's ToolNode calls them.
"""

from __future__ import annotations

from datetime import datetime

import requests

from trip_agent.tools import (
    _country_core,
    _currency_core,
    _highlights_core,
    _holidays_core,
    _weather_core,
    convert_currency,
    get_country_info,
    get_destination_highlights,
    get_public_holidays,
    get_weather,
    save_itinerary,
    set_approval_gate,
)

# --- Canned API payloads ---------------------------------------------------- #

GEOCODE_ROME = {
    "results": [
        {"latitude": 41.9, "longitude": 12.5, "name": "Rome", "country": "Italy"}
    ]
}
FORECAST_2D = {
    "daily": {
        "time": ["2026-03-01", "2026-03-02"],
        "temperature_2m_max": [20.0, 22.0],  # avg 21.0
        "temperature_2m_min": [10.0, 12.0],  # avg 11.0
        "precipitation_sum": [0.0, 3.0],  # one day > 1mm -> 1 rainy day
    }
}
ARCHIVE_DEC = {
    "daily": {
        "time": ["2025-12-01", "2025-12-02"],
        "temperature_2m_max": [13.0, 14.0],  # avg 13.5
        "temperature_2m_min": [5.0, 6.0],  # avg 5.5
        "precipitation_sum": [0.0, 3.0],
    }
}
GEOCODE_ALEXANDRIA = {
    "results": [
        {"latitude": 31.2, "longitude": 29.9, "name": "Alexandria", "country": "Egypt", "population": 5200000},
        {"latitude": 38.8, "longitude": -77.0, "name": "Alexandria", "country": "United States", "population": 159000},
    ]
}
# A famous city whose only namesake is a small town -> must NOT be flagged.
GEOCODE_ROME_PLUS_TINY = {
    "results": [
        {"latitude": 41.9, "longitude": 12.5, "name": "Rome", "country": "Italy", "population": 2800000},
        {"latitude": 34.2, "longitude": -85.1, "name": "Rome", "country": "United States", "population": 36000},
    ]
}
COUNTRIES = [
    {
        "name": {"common": "Italy", "official": "Italian Republic"},
        "capital": ["Rome"],
        "currencies": {"EUR": {"name": "Euro", "symbol": "E"}},
        "languages": {"ita": "Italian"},
        "region": "Europe",
        "subregion": "Southern Europe",
        "altSpellings": ["IT", "Italia"],
        "cca2": "IT",
    }
]
RATES_USD = {"result": "success", "base_code": "USD", "rates": {"EUR": 0.9, "JPY": 150.0}}
HOLIDAYS_IT = [
    {"date": "2026-01-01", "name": "New Year's Day", "global": True},
    {"date": "2026-04-05", "name": "Easter Sunday", "global": True},
    {"date": "2026-08-15", "name": "Assumption Day", "global": True},
    {"date": "2026-09-19", "name": "Naples local feast", "global": False},  # regional
]
WIKIVOYAGE_ROME = {
    "type": "standard",
    "title": "Rome",
    "extract": "Rome, the 'Eternal City', is the capital of Italy, famed for the Colosseum.",
    "content_urls": {"desktop": {"page": "https://en.wikivoyage.org/wiki/Rome"}},
}


# --------------------------------------------------------------------------- #
# get_weather
# --------------------------------------------------------------------------- #
def test_get_weather_success(patch_get):
    patch_get(
        {
            "geocoding-api": GEOCODE_ROME,
            "api.open-meteo.com/v1/forecast": FORECAST_2D,
        }
    )
    out = get_weather.invoke({"city": "Rome", "days": 2})
    assert "Rome, Italy" in out
    assert "avg high 21.0C" in out
    assert "avg low 11.0C" in out
    assert "1 rainy day" in out


def test_get_weather_city_not_found(patch_get):
    # Open-Meteo returns no "results" key when the city is unknown.
    patch_get({"geocoding-api": {"results": []}})
    out = get_weather.invoke({"city": "Nowhereville", "days": 3})
    assert "Could not find" in out
    assert "Nowhereville" in out


def test_get_weather_network_error_returns_string(patch_get):
    # A connection error must become a clean string, not a raised exception.
    patch_get({"geocoding-api": requests.exceptions.ConnectionError("boom")})
    out = get_weather.invoke({"city": "Rome", "days": 3})
    assert isinstance(out, str)
    assert "Network error" in out or "Could not look up" in out


def test_get_weather_clamps_days(patch_get):
    # days > 16 must be clamped to 16 (Open-Meteo's forecast horizon). We assert
    # on the exact params the tool sent to the forecast endpoint.
    calls: list[tuple] = []
    patch_get(
        {"geocoding-api": GEOCODE_ROME, "api.open-meteo.com/v1/forecast": FORECAST_2D},
        call_log=calls,
    )
    get_weather.invoke({"city": "Rome", "days": 99})
    forecast_params = next(params for url, params in calls if "forecast" in url)
    assert forecast_params["forecast_days"] == 16


def test_get_weather_uses_climate_for_other_month(patch_get, monkeypatch):
    # A month that isn't the current one is beyond the 16-day forecast, so the
    # tool must fall back to historical climate (and SAY it's not a forecast).
    # Pin "now" to June 2026 so month=12 (December) is deterministically "other".
    import trip_agent.tools as t

    class _FixedNow:
        @staticmethod
        def now():
            return datetime(2026, 6, 18)

    monkeypatch.setattr(t, "datetime", _FixedNow)
    patch_get({"geocoding-api": GEOCODE_ROME, "archive-api": ARCHIVE_DEC})

    out = get_weather.invoke({"city": "Rome", "month": 12})
    assert "Typical weather" in out
    assert "NOT a live forecast" in out
    assert "December" in out
    assert "13.5C" in out and "5.5C" in out  # winter, not the summer forecast


def test_get_weather_flags_ambiguous_city(patch_get):
    # "Alexandria" exists in Egypt and the US -> warn and list the alternative.
    patch_get(
        {"geocoding-api": GEOCODE_ALEXANDRIA, "api.open-meteo.com/v1/forecast": FORECAST_2D}
    )
    out = get_weather.invoke({"city": "Alexandria", "days": 2})
    assert "ambiguous" in out.lower()
    assert "Egypt" in out  # the assumed (top-ranked) match
    assert "United States" in out  # the listed alternative


def test_get_weather_ignores_tiny_namesakes(patch_get):
    # Rome (Italy) vs a 36k-person Rome, USA -> NOT worth flagging as ambiguous.
    patch_get(
        {"geocoding-api": GEOCODE_ROME_PLUS_TINY, "api.open-meteo.com/v1/forecast": FORECAST_2D}
    )
    out = get_weather.invoke({"city": "Rome", "days": 2})
    assert "ambiguous" not in out.lower()


# --------------------------------------------------------------------------- #
# get_country_info
# --------------------------------------------------------------------------- #
def test_get_country_info_success(patch_get):
    patch_get({"githubusercontent.com": COUNTRIES})
    out = get_country_info.invoke({"country": "Italy"})
    assert "capital: Rome" in out
    assert "currency code: EUR" in out
    assert "ISO code: IT" in out  # needed to chain into get_public_holidays
    assert "Italian" in out
    assert "Europe" in out


def test_get_country_info_not_found(patch_get):
    patch_get({"githubusercontent.com": COUNTRIES})
    out = get_country_info.invoke({"country": "Atlantis"})
    assert "No country found" in out


def test_get_country_info_http_error(patch_get):
    patch_get({"githubusercontent.com": requests.exceptions.ConnectionError("down")})
    out = get_country_info.invoke({"country": "Italy"})
    assert "Could not load country data" in out


# --------------------------------------------------------------------------- #
# convert_currency
# --------------------------------------------------------------------------- #
def test_convert_currency_success(patch_get):
    patch_get({"open.er-api.com": RATES_USD})
    out = convert_currency.invoke(
        {"amount": 500, "from_currency": "usd", "to_currency": "eur"}
    )
    assert "500.00 USD" in out
    assert "450.00 EUR" in out  # 500 * 0.9
    assert "0.9000" in out


def test_convert_currency_unknown_target(patch_get):
    patch_get({"open.er-api.com": RATES_USD})
    out = convert_currency.invoke(
        {"amount": 100, "from_currency": "USD", "to_currency": "XYZ"}
    )
    assert "No exchange rate available" in out


def test_convert_currency_service_failure(patch_get):
    # The service replies but signals an unknown base currency.
    patch_get({"open.er-api.com": {"result": "error"}})
    out = convert_currency.invoke(
        {"amount": 100, "from_currency": "ZZZ", "to_currency": "USD"}
    )
    assert "did not recognise" in out


# --------------------------------------------------------------------------- #
# get_public_holidays
# --------------------------------------------------------------------------- #
def test_get_public_holidays_success(patch_get):
    patch_get({"date.nager.at": HOLIDAYS_IT})
    out = get_public_holidays.invoke({"country_code": "it", "year": 2026})
    assert "IT 2026" in out
    assert "New Year's Day" in out
    assert "2026-01-01" in out
    # Regional (global=False) holidays are filtered out as noise.
    assert "Naples local feast" not in out


def test_get_public_holidays_defaults_to_current_year(patch_get):
    # Omitting year must not crash; the route matches any year substring.
    patch_get({"date.nager.at": HOLIDAYS_IT})
    out = get_public_holidays.invoke({"country_code": "IT"})
    assert "New Year's Day" in out


def test_get_public_holidays_unknown_code(patch_get):
    # Nager replies 404 for a bad ISO code -> clean, hint-bearing error string.
    patch_get({"date.nager.at": requests.exceptions.HTTPError("404 error")})
    out = get_public_holidays.invoke({"country_code": "ZZ", "year": 2026})
    assert "Could not fetch holidays" in out
    assert "ZZ" in out


# --------------------------------------------------------------------------- #
# get_destination_highlights
# --------------------------------------------------------------------------- #
def test_get_destination_highlights_success(patch_get):
    patch_get({"en.wikivoyage.org": WIKIVOYAGE_ROME})
    out = get_destination_highlights.invoke({"city": "Rome"})
    assert "Rome" in out
    assert "Colosseum" in out
    assert "wikivoyage.org/wiki/Rome" in out


def test_get_destination_highlights_falls_back_to_wikipedia(patch_get):
    # Wikivoyage has no extract -> fall back to Wikipedia.
    wikipedia = {
        "type": "standard",
        "title": "Smalltown",
        "extract": "Smalltown is a quiet place.",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Smalltown"}},
    }
    patch_get(
        {
            "en.wikivoyage.org": {"type": "standard", "title": "Smalltown"},  # no extract
            "en.wikipedia.org": wikipedia,
        }
    )
    out = get_destination_highlights.invoke({"city": "Smalltown"})
    assert "quiet place" in out
    assert "Wikipedia" in out


def test_get_destination_highlights_not_found(patch_get):
    patch_get(
        {
            "en.wikivoyage.org": requests.exceptions.HTTPError("404"),
            "en.wikipedia.org": requests.exceptions.HTTPError("404"),
        }
    )
    out = get_destination_highlights.invoke({"city": "Zzznowhere"})
    assert "Could not find travel info" in out


# --------------------------------------------------------------------------- #
# retry + backoff (transient failures should self-heal; backoff is mocked fast)
# --------------------------------------------------------------------------- #
class _Resp:
    """Tiny response stand-in for the stateful retry tests."""

    def __init__(self, data, status_code: int = 200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}")

    def json(self):
        return self._data


def test_retry_then_success(monkeypatch):
    import trip_agent.tools as t

    monkeypatch.setenv("MAX_HTTP_RETRIES", "2")
    calls = {"n": 0}

    def flaky_get(url, params=None, timeout=None, headers=None):
        calls["n"] += 1
        if calls["n"] == 1:  # first attempt drops the connection...
            raise requests.exceptions.ConnectionError("flaky network")
        return _Resp(RATES_USD)  # ...retry succeeds

    monkeypatch.setattr(t.requests, "get", flaky_get)
    out = convert_currency.invoke(
        {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}
    )
    assert "90.00 EUR" in out  # 100 * 0.9 -> the retry produced a real answer
    assert calls["n"] == 2  # failed once, retried once, succeeded


def test_retry_exhausts_on_429(monkeypatch):
    import trip_agent.tools as t

    monkeypatch.setenv("MAX_HTTP_RETRIES", "2")
    calls = {"n": 0}

    def rate_limited_get(url, params=None, timeout=None, headers=None):
        calls["n"] += 1
        return _Resp(None, status_code=429)  # always rate-limited

    monkeypatch.setattr(t.requests, "get", rate_limited_get)
    out = get_country_info.invoke({"country": "Italy"})
    assert "429" in out and "retries" in out  # clean error, not an exception
    assert calls["n"] == 3  # 1 initial + 2 retries


def test_no_retry_on_404(monkeypatch):
    import trip_agent.tools as t

    monkeypatch.setenv("MAX_HTTP_RETRIES", "2")
    calls = {"n": 0}

    def not_found_get(url, params=None, timeout=None, headers=None):
        calls["n"] += 1
        return _Resp(None, status_code=404)  # permanent -> must NOT retry

    monkeypatch.setattr(t.requests, "get", not_found_get)
    out = get_country_info.invoke({"country": "Italy"})
    assert "HTTP error" in out
    assert calls["n"] == 1  # tried once, gave up immediately


# --------------------------------------------------------------------------- #
# structured cores (each tool builds a typed dict, then renders the string)
# --------------------------------------------------------------------------- #
def test_country_core_returns_structured_dict(patch_get):
    patch_get({"githubusercontent.com": COUNTRIES})
    d = _country_core("Italy")
    assert isinstance(d, dict)
    assert d["iso_code"] == "IT"
    assert d["currency_codes"] == ["EUR"]  # a list, not a pre-joined string
    assert d["capital"] == "Rome"
    assert d["languages"] == ["Italian"]


def test_currency_core_returns_structured_dict(patch_get):
    patch_get({"open.er-api.com": RATES_USD})
    d = _currency_core(100, "usd", "eur")
    assert isinstance(d, dict)
    assert d["from"] == "USD" and d["to"] == "EUR"
    assert d["rate"] == 0.9 and d["converted"] == 90.0


def test_weather_core_returns_structured_dict(patch_get):
    patch_get({"geocoding-api": GEOCODE_ROME, "api.open-meteo.com/v1/forecast": FORECAST_2D})
    d = _weather_core("Rome", days=2)
    assert isinstance(d, dict)
    assert d["kind"] == "forecast"
    assert d["avg_high_c"] == 21.0 and d["rainy_days"] == 1
    assert d["source"] == "open-meteo"


def test_holidays_core_returns_structured_dict(patch_get):
    patch_get({"date.nager.at": HOLIDAYS_IT})
    d = _holidays_core("IT", 2026)
    assert isinstance(d, dict)
    assert d["country_code"] == "IT" and d["year"] == 2026
    assert d["total"] == 3  # nationwide only (the regional one is filtered)
    assert d["holidays"][0] == {"date": "2026-01-01", "name": "New Year's Day"}


def test_highlights_core_returns_structured_dict(patch_get):
    patch_get({"en.wikivoyage.org": WIKIVOYAGE_ROME})
    d = _highlights_core("Rome")
    assert isinstance(d, dict)
    assert d["source"] == "Wikivoyage"
    assert "Colosseum" in d["extract"]
    assert "wikivoyage.org/wiki/Rome" in d["url"]


def test_core_returns_error_string_on_failure(patch_get):
    # On failure a core returns a plain string (which the @tool passes through).
    patch_get({"open.er-api.com": {"result": "error"}})
    assert isinstance(_currency_core(1, "ZZZ", "USD"), str)


# --------------------------------------------------------------------------- #
# caching
# --------------------------------------------------------------------------- #
def test_cache_prevents_duplicate_calls(patch_get):
    calls: list[str] = []
    patch_get({"githubusercontent.com": COUNTRIES}, call_log=calls)
    get_country_info.invoke({"country": "Italy"})
    get_country_info.invoke({"country": "Italy"})
    # Two tool calls, but only ONE network request thanks to the in-memory cache.
    assert len(calls) == 1


# --------------------------------------------------------------------------- #
# save_itinerary + human-in-the-loop gate
# --------------------------------------------------------------------------- #
def test_save_itinerary_writes_when_approved(tmp_path, monkeypatch):
    monkeypatch.setattr("trip_agent.tools._outputs_dir", lambda: tmp_path)
    set_approval_gate(lambda summary: True)
    out = save_itinerary.invoke({"summary": "# My Trip\nDay 1: Rome"})
    assert "Itinerary saved to" in out
    files = list(tmp_path.glob("itinerary_*.md"))
    assert len(files) == 1
    assert "Day 1: Rome" in files[0].read_text(encoding="utf-8")


def test_save_itinerary_blocked_when_denied(tmp_path, monkeypatch):
    monkeypatch.setattr("trip_agent.tools._outputs_dir", lambda: tmp_path)
    set_approval_gate(lambda summary: False)  # human says "no"
    out = save_itinerary.invoke({"summary": "should not be written"})
    assert "cancelled" in out.lower()
    # The Responsible-AI guarantee: nothing was written.
    assert list(tmp_path.glob("itinerary_*.md")) == []
