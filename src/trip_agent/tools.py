"""External tools the agent can call.

The whole point of this project: the LLM decides *which* of these to call and
with *what arguments*. We don't write an if/else pipeline — we expose tools with
precise docstrings, and the model reads those docstrings to plan its calls.

Design rules every tool follows (production-minded):
1. Precise docstring. The docstring IS the tool's API contract for the LLM, so
   it states what the tool does, its args, and what it returns.
2. Never raise. A tool that throws would crash the graph. Instead each tool
   catches everything and returns a human-readable error STRING, which the model
   then sees as a ToolMessage and can react to ("the weather service is down").
3. Cache reads. A simple in-memory cache avoids hitting the same URL twice in a
   single run (the model sometimes repeats a lookup). Action tools are not
   cached.
4. Free + keyless. Every endpoint here is a public, free API requiring no key,
   so anyone can run the agent end-to-end with zero secrets.
"""

from __future__ import annotations

import calendar
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import requests
from langchain_core.tools import tool

from .config import get_settings

# A descriptive User-Agent is good manners (and required by some APIs like
# Wikipedia/Wikivoyage, which throttle or block anonymous clients).
_HEADERS = {"User-Agent": "trip-planner-agent/1.0"}

# Transient HTTP statuses worth retrying: rate limit + the standard 5xx family.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# --------------------------------------------------------------------------- #
# Human-in-the-loop approval gate (Responsible AI, Phase 1)
# --------------------------------------------------------------------------- #
# save_itinerary is the ONLY tool that changes the world (writes a file), so it
# must never run silently. We route it through a pluggable approval gate:
#   - default gate auto-approves, so tests and non-interactive runs don't block
#     on input();
#   - run.py installs an interactive y/N gate that prints the proposed plan
#     first.
# This keeps the approval policy in ONE place and out of the agent's reasoning.
# PHASE 2: replace this with a graph-level interrupt_before on the tools node,
# driven by the MemorySaver checkpointer, so approval becomes part of the graph.
_approval_gate: Callable[[str], bool] = lambda summary: True


def set_approval_gate(gate: Callable[[str], bool]) -> None:
    """Install the function that decides whether a save may proceed.

    The gate receives the proposed itinerary text and returns True to allow the
    write. The CLI uses this to ask the human; tests use it to simulate y/N.
    """
    global _approval_gate
    _approval_gate = gate

# --------------------------------------------------------------------------- #
# HTTP plumbing + a tiny in-memory cache
# --------------------------------------------------------------------------- #

# Cache keyed by (url, sorted-params-tuple). Lives for the process lifetime,
# which for the CLI means "one run". WHY in-memory and not Redis: this is a
# single-process agent; the goal is only to avoid duplicate calls within a run,
# not cross-process caching. Phase 2 could swap in a TTL/Redis cache.
_CACHE: dict[tuple, Any] = {}


def clear_cache() -> None:
    """Reset the request cache. Used by tests to keep cases isolated."""
    _CACHE.clear()


def _get_json(url: str, params: dict | None = None) -> tuple[Any, str | None]:
    """GET `url` and parse JSON, with caching and graceful failure.

    Returns a (data, error) pair — exactly one is non-None:
      - success -> (parsed_json, None)
      - failure -> (None, "clear error message")

    WHY this shape: it forces every caller to handle the error path explicitly
    and keeps all network/JSON failure handling in ONE place instead of repeated
    try/except blocks inside every tool.
    """
    settings = get_settings()
    cache_key = (url, tuple(sorted((params or {}).items())))
    if cache_key in _CACHE:
        return _CACHE[cache_key], None

    # Retry loop: transient failures (timeout, dropped connection, 429/5xx) get
    # `max_http_retries` more attempts with exponential backoff (0.5s, 1s, ...).
    # Permanent failures (4xx other than 429, non-JSON) fail immediately — no
    # point retrying a 404. `last_error` holds the most recent transient error so
    # we can report it if every attempt fails.
    last_error = ""
    for attempt in range(settings.max_http_retries + 1):
        transient = False
        try:
            resp = requests.get(
                url, params=params, timeout=settings.http_timeout, headers=_HEADERS
            )
            if resp.status_code in _RETRYABLE_STATUS:
                last_error = f"HTTP {resp.status_code} from {url}"
                transient = True
            else:
                resp.raise_for_status()  # raises on other 4xx -> permanent
                _CACHE[cache_key] = resp.json()
                return _CACHE[cache_key], None
        except requests.exceptions.Timeout:
            last_error = f"Request to {url} timed out after {settings.http_timeout}s."
            transient = True
        except requests.exceptions.ConnectionError as exc:
            last_error = f"Network error contacting {url}: {exc}."
            transient = True
        except requests.exceptions.HTTPError as exc:
            return None, f"HTTP error from {url}: {exc}."  # permanent (e.g. 404)
        except requests.exceptions.RequestException as exc:
            # Catch-all for any other requests error (TooManyRedirects, chunked
            # encoding, etc.) so an unusual network failure can never crash the
            # graph — we treat it as transient and retry.
            last_error = f"Network error contacting {url}: {exc}."
            transient = True
        except ValueError:
            # resp.json() failed -> non-JSON body (e.g. an HTML error page).
            return None, f"Invalid (non-JSON) response from {url}."

        # Only transient errors reach here. Back off before the next attempt.
        if transient and attempt < settings.max_http_retries:
            time.sleep(0.5 * (2**attempt))

    return None, f"{last_error} (after {settings.max_http_retries} retries)."


# --------------------------------------------------------------------------- #
# Tool 1: weather
# --------------------------------------------------------------------------- #


def _geocode(city: str) -> tuple[dict | None, str, str | None]:
    """Geocode a city to a place record, flagging same-name ambiguity.

    Returns (place, ambiguity_note, error). We fetch the top 5 matches (not 1)
    so we can warn when a name like "Alexandria" exists in several countries: we
    pick Open-Meteo's top-ranked match but tell the agent about the alternatives,
    so it can re-ask with a more specific name (handling #7 ambiguity).
    """
    geo, err = _get_json(
        "https://geocoding-api.open-meteo.com/v1/search", {"name": city, "count": 5}
    )
    if err:
        return None, "", f"Could not look up '{city}': {err}"
    results = (geo or {}).get("results")
    if not results:
        return None, "", f"Could not find a city named '{city}'. Try a more specific name."

    place = results[0]
    # Collect same-name matches in a DIFFERENT country -> genuine ambiguity. We
    # require the alternative to be a sizeable place (>=100k people) so we don't
    # flag world-famous cities against their tiny namesakes (e.g. "Tokyo, Nepal"
    # or "Rome, USA"). "Alexandria" (Egypt vs USA, both large) still flags.
    alts = []
    for r in results[1:]:
        same_name = r.get("name", "").lower() == place.get("name", "").lower()
        other_country = r.get("country") and r.get("country") != place.get("country")
        significant = (r.get("population") or 0) >= 100_000
        if same_name and other_country and significant:
            alts.append(f"{r['name']}, {r['country']}")
    note = ""
    if alts:
        note = (
            f" (Note: '{city}' is ambiguous — assumed "
            f"{place.get('name')}, {place.get('country')}; also matches "
            f"{'; '.join(dict.fromkeys(alts[:3]))}. Re-ask with a country if wrong.)"
        )
    return place, note, None


def _summarize_daily(daily: dict) -> tuple[float, float, int, int] | None:
    """Reduce Open-Meteo daily arrays to (avg_high, avg_low, rainy_days, n_days)."""
    highs = [h for h in (daily.get("temperature_2m_max") or []) if h is not None]
    lows = [low for low in (daily.get("temperature_2m_min") or []) if low is not None]
    rain = daily.get("precipitation_sum") or []
    if not highs or not lows:
        return None
    avg_high = sum(highs) / len(highs)
    avg_low = sum(lows) / len(lows)
    # >1 mm of precipitation = a "rainy day" — a simple, defensible threshold.
    rainy = sum(1 for mm in rain if mm and mm > 1.0)
    return avg_high, avg_low, rainy, len(highs)


def _climate_core(lat: float, lon: float, label: str, month: int, now: datetime) -> dict | str:
    """Structured typical-climate data for a month, or an error string.

    WHY historical: the free forecast only reaches ~16 days. For "a trip in
    December" we instead report what that month is usually like, using the
    Open-Meteo archive — labelled clearly as climate, not a forecast.
    """
    month_name = calendar.month_name[month]
    # If the month hasn't happened yet this year, last year is the latest
    # complete record; otherwise this year's already-passed month is fine.
    year = now.year if month < now.month else now.year - 1
    last_day = calendar.monthrange(year, month)[1]
    arch, err = _get_json(
        "https://archive-api.open-meteo.com/v1/archive",
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": f"{year}-{month:02d}-01",
            "end_date": f"{year}-{month:02d}-{last_day:02d}",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
    )
    if err:
        return f"Found {label} but could not fetch historical weather: {err}"
    summary = _summarize_daily((arch or {}).get("daily", {}))
    if summary is None:
        return f"Historical weather for {label} in {month_name} was unavailable."
    avg_high, avg_low, rainy, _n = summary
    return {
        "kind": "climate",
        "city": label,
        "avg_high_c": round(avg_high, 1),
        "avg_low_c": round(avg_low, 1),
        "rainy_days": rainy,
        "month": month_name,
        "year": year,
        "source": "open-meteo-archive",
    }


def _weather_core(city: str, days: int = 7, month: int = 0) -> dict | str:
    """Structured weather (forecast or climate), or an error string."""
    place, ambiguity, err = _geocode(city)
    if err:
        return err
    lat, lon = place["latitude"], place["longitude"]
    label = f"{place.get('name', city)}, {place.get('country', '')}".strip(", ")

    now = datetime.now()
    # A specific (non-current) month is beyond the forecast window -> climate.
    if month and 1 <= int(month) <= 12 and int(month) != now.month:
        result = _climate_core(lat, lon, label, int(month), now)
        if isinstance(result, dict):
            result["ambiguity"] = ambiguity
        return result

    # Otherwise: a near-term live forecast.
    days = max(1, min(int(days), 16))
    forecast, err = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "forecast_days": days,
            "timezone": "auto",
        },
    )
    if err:
        return f"Found {label} but could not fetch its forecast: {err}"
    summary = _summarize_daily((forecast or {}).get("daily", {}))
    if summary is None:
        return f"Forecast data for {label} was empty or malformed."
    avg_high, avg_low, rainy, n = summary
    return {
        "kind": "forecast",
        "city": label,
        "avg_high_c": round(avg_high, 1),
        "avg_low_c": round(avg_low, 1),
        "rainy_days": rainy,
        "days": n,
        "source": "open-meteo",
        "ambiguity": ambiguity,
    }


def _format_weather(d: dict) -> str:
    ambiguity = d.get("ambiguity", "")
    # ASCII "C" (not the degree symbol) keeps this encodable on any console.
    if d["kind"] == "forecast":
        return (
            f"Weather for {d['city']} over the next {d['days']} day(s): "
            f"avg high {d['avg_high_c']:.1f}C, avg low {d['avg_low_c']:.1f}C, "
            f"{d['rainy_days']} rainy day(s)." + ambiguity
        )
    return (
        f"Typical weather for {d['city']} in {d['month']} (historical {d['year']}, "
        f"NOT a live forecast): avg high {d['avg_high_c']:.1f}C, "
        f"avg low {d['avg_low_c']:.1f}C, ~{d['rainy_days']} rainy day(s) that month."
        + ambiguity
    )


@tool
def get_weather(city: str, days: int = 7, month: int = 0) -> str:
    """Get weather for a city: a live forecast, or typical climate for a month.

    Use this to ground any claim about temperature or rain for the trip.

    Args:
        city: City name, e.g. "Rome" or "Tokyo".
        days: Forecast horizon in days (1-16; clamped). Used for the near-term
            forecast only.
        month: Optional trip month as a number 1-12. Open-Meteo can only forecast
            ~16 days ahead, so if you pass a month that is NOT the current month,
            this returns TYPICAL (historical climate) weather for that month
            instead of a live forecast — and clearly says so. Leave 0 for a
            forecast.

    Returns:
        A one-line summary (avg high/low in Celsius + rainy days), labelled as
        either a forecast or a typical-climate figure, or a clear error message.
    """
    result = _weather_core(city, days, month)
    return result if isinstance(result, str) else _format_weather(result)


# --------------------------------------------------------------------------- #
# Tool 2: country facts
# --------------------------------------------------------------------------- #


# The country dataset URL. NOTE: this project originally used
# restcountries.com/v3.1, but in 2026 every restcountries version was deprecated
# behind a mandatory API key — which breaks our "free, keyless" rule. We migrated
# to the open dataset that restcountries was itself built from (mledoze/countries
# on GitHub), served keyless over raw.githubusercontent.com. Same fields, no key,
# fully free.
_COUNTRIES_DATASET_URL = (
    "https://raw.githubusercontent.com/mledoze/countries/master/countries.json"
)


def _find_country(dataset: list, query: str) -> dict | None:
    """Find a country record by name (case-insensitive, exact then partial).

    WHY exact-first: "Niger" should not match "Nigeria". We try common/official
    exact names first, then fall back to a substring match for forgiving input.
    """
    q = query.strip().lower()

    def names(rec: dict) -> list[str]:
        name = rec.get("name", {})
        out = [name.get("common", ""), name.get("official", "")]
        out += rec.get("altSpellings", [])
        return [n.lower() for n in out if n]

    for rec in dataset:  # exact match
        if q in names(rec):
            return rec
    for rec in dataset:  # partial match
        if any(q in n for n in names(rec)):
            return rec
    return None


# DESIGN (structured tool outputs): every read tool is split into a `_*_core`
# that returns a typed **dict** of the data (or an error string on failure) and a
# `_format_*` that renders the LLM-facing string from that dict. The @tool wrapper
# returns the string (which is what the model consumes), but the dict is available
# for tests and UIs that want the structured data instead of parsing prose.
def _country_core(country: str) -> dict | str:
    """Structured country facts, or an error string."""
    # The dataset is one ~1.4 MB JSON file. _get_json caches it, so the first
    # country lookup downloads it and every later lookup in the same run is free.
    dataset, err = _get_json(_COUNTRIES_DATASET_URL)
    if err:
        return f"Could not load country data: {err}"
    if not isinstance(dataset, list):
        return "Country data was not in the expected format."
    info = _find_country(dataset, country)
    if info is None:
        return f"No country found matching '{country}'."

    return {
        "name": info.get("name", {}).get("common", country.title()),
        "capital": ", ".join(info.get("capital", [])) or "unknown",
        # currencies is a dict {"EUR": {...}} — we want the CODE(s) (its keys).
        "currency_codes": list((info.get("currencies") or {}).keys()),
        # ISO 3166-1 alpha-2 (e.g. "IT") — the model needs it for holidays.
        "iso_code": info.get("cca2", "") or "unknown",
        "languages": list((info.get("languages") or {}).values()),
        "region": info.get("region", "unknown"),
        "subregion": info.get("subregion", ""),
    }


def _format_country(d: dict) -> str:
    currency = ", ".join(d["currency_codes"]) or "unknown"
    languages = ", ".join(d["languages"]) or "unknown"
    region = f"{d['region']} ({d['subregion']})" if d["subregion"] else d["region"]
    # Plain ASCII separator (not an em-dash) so it encodes cleanly on any console.
    return (
        f"{d['name']} - capital: {d['capital']}; currency code: {currency}; "
        f"ISO code: {d['iso_code']}; languages: {languages}; region: {region}."
    )


@tool
def get_country_info(country: str) -> str:
    """Get key facts about a country: capital, currency code, languages, region.

    Use this to ground claims about a destination and, importantly, to discover:
      - the local currency CODE (for convert_currency),
      - the capital city (a good default city for get_weather),
      - the ISO 3166 country CODE, e.g. "IT" (for get_public_holidays).

    Args:
        country: Country name, e.g. "Italy" or "Japan".

    Returns:
        A short summary (capital, currency code, ISO code, languages, region), or
        a clear error message if the lookup fails.
    """
    result = _country_core(country)
    return result if isinstance(result, str) else _format_country(result)


# --------------------------------------------------------------------------- #
# Tool 3: currency conversion
# --------------------------------------------------------------------------- #


def _currency_core(amount: float, from_currency: str, to_currency: str) -> dict | str:
    """Structured currency conversion, or an error string."""
    src = from_currency.strip().upper()
    dst = to_currency.strip().upper()
    data, err = _get_json(f"https://open.er-api.com/v6/latest/{src}")
    if err:
        return f"Could not fetch exchange rates for {src}: {err}"
    if (data or {}).get("result") != "success":
        return f"Exchange-rate service did not recognise the currency '{src}'."
    rates = data.get("rates", {})
    if dst not in rates:
        return f"No exchange rate available from {src} to {dst}."
    rate = rates[dst]
    return {
        "amount": float(amount),
        "from": src,
        "to": dst,
        "rate": rate,
        "converted": float(amount) * rate,
    }


def _format_currency(d: dict) -> str:
    return (
        f"{d['amount']:,.2f} {d['from']} = {d['converted']:,.2f} {d['to']} "
        f"(rate: 1 {d['from']} = {d['rate']:.4f} {d['to']})."
    )


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount of money between two currencies at the latest rate.

    Use this to express a budget in the destination's local currency. Get the
    destination currency CODE from get_country_info first if you don't know it.

    Args:
        amount: How much money to convert, e.g. 500.
        from_currency: ISO 4217 code of the source currency, e.g. "USD".
        to_currency: ISO 4217 code of the target currency, e.g. "EUR".

    Returns:
        The converted amount and the exchange rate used, or a clear error
        message if the lookup fails.
    """
    result = _currency_core(amount, from_currency, to_currency)
    return result if isinstance(result, str) else _format_currency(result)


# --------------------------------------------------------------------------- #
# Tool 4: public holidays
# --------------------------------------------------------------------------- #


def _holidays_core(country_code: str, year: int = 0) -> dict | str:
    """Structured nationwide public holidays, or an error string."""
    code = country_code.strip().upper()
    if year <= 0:
        year = datetime.now().year
    data, err = _get_json(f"https://date.nager.at/api/v3/PublicHolidays/{year}/{code}")
    if err:
        # Nager returns 404 for an unknown country code -> a clear hint.
        return (
            f"Could not fetch holidays for '{code}' in {year}: {err} "
            "(is the ISO country code correct?)"
        )
    if not isinstance(data, list) or not data:
        return f"No public holidays found for {code} in {year}."
    # Keep only nationwide ("global") holidays — regional ones add noise.
    nationwide = [h for h in data if h.get("global")] or data
    return {
        "country_code": code,
        "year": year,
        "total": len(nationwide),
        "holidays": [{"date": h["date"], "name": h["name"]} for h in nationwide],
    }


def _format_holidays(d: dict) -> str:
    # Cap the list so the model gets a digestible summary.
    lines = [f"{h['date']} {h['name']}" for h in d["holidays"][:10]]
    more = "" if d["total"] <= 10 else f" (+{d['total'] - 10} more)"
    return (
        f"Public holidays in {d['country_code']} {d['year']}: "
        + "; ".join(lines)
        + more
        + "."
    )


@tool
def get_public_holidays(country_code: str, year: int = 0) -> str:
    """List the nationwide public holidays for a country in a given year.

    Useful for trip planning: holidays mean closures, crowds, and higher prices.
    Get the ISO country CODE (e.g. "IT") from get_country_info first.

    Args:
        country_code: ISO 3166-1 alpha-2 country code, e.g. "IT", "JP", "EG".
        year: Calendar year, e.g. 2026. Defaults to the current year if omitted.

    Returns:
        Up to ~10 nationwide holidays (date + name), or a clear error message.
    """
    result = _holidays_core(country_code, year)
    return result if isinstance(result, str) else _format_holidays(result)


# --------------------------------------------------------------------------- #
# Tool 5: destination highlights (travel guide)
# --------------------------------------------------------------------------- #


def _highlights_core(city: str) -> dict | str:
    """Structured destination blurb (name/source/extract/url), or an error string."""
    title = quote(city.strip().replace(" ", "_"))
    # Try the travel-focused wiki first, then the general one. Both expose the
    # same REST "summary" shape, so the parsing is identical.
    for host, label in (("en.wikivoyage.org", "Wikivoyage"), ("en.wikipedia.org", "Wikipedia")):
        data, err = _get_json(f"https://{host}/api/rest_v1/page/summary/{title}")
        if err or not isinstance(data, dict):
            continue
        extract = (data.get("extract") or "").strip()
        if not extract:
            continue
        # Keep the blurb digestible for the model; trim on a word boundary.
        if len(extract) > 500:
            extract = extract[:500].rsplit(" ", 1)[0] + "..."
        return {
            "name": data.get("title", city),
            "source": label,
            "extract": extract,
            "url": (data.get("content_urls", {}).get("desktop", {}) or {}).get("page", ""),
        }
    return f"Could not find travel info for '{city}'. Try a more specific place name."


def _format_highlights(d: dict) -> str:
    link = f" Read more: {d['url']}" if d["url"] else ""
    return f"{d['name']} (via {d['source']}): {d['extract']}{link}"


@tool
def get_destination_highlights(city: str) -> str:
    """Get a short travel description of a city (what it's known for).

    Use this to add colour to a plan: a quick overview of a destination and a
    link for the traveller to read more. Sourced from Wikivoyage (a travel wiki),
    falling back to Wikipedia.

    Args:
        city: City or place name, e.g. "Rome" or "Kyoto".

    Returns:
        A short description plus a link, or a clear error message if not found.
    """
    result = _highlights_core(city)
    return result if isinstance(result, str) else _format_highlights(result)


# --------------------------------------------------------------------------- #
# Tool 6: save itinerary (an ACTION tool — gated by human approval)
# --------------------------------------------------------------------------- #


def _outputs_dir() -> Path:
    """Resolve <project_root>/outputs, independent of the current directory.

    WHY compute from __file__: the CLI might be launched from anywhere, but the
    saved itineraries should always land in the project's outputs/ folder.
    """
    # tools.py -> trip_agent -> src -> project root
    outputs = Path(__file__).resolve().parents[2] / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    return outputs


@tool
def save_itinerary(summary: str) -> str:
    """Save the finalised trip itinerary to a Markdown file on disk.

    This is an ACTION tool: it changes the world (writes a file). Per our
    Responsible-AI policy the agent must only call it AFTER the user has
    confirmed, and the CLI additionally asks for an explicit y/N before the
    write actually happens.

    Args:
        summary: The full itinerary text to save, in Markdown.

    Returns:
        The path of the written file, or a clear error message on failure.
    """
    # PHASE 2: replace the CLI's y/N prompt with a graph-level interrupt_before
    # on the tools node, using the MemorySaver checkpointer to pause/resume.
    #
    # Human-in-the-loop gate: refuse to write unless the human approves. The gate
    # is the choke point the LLM cannot bypass — even if the model decides to
    # save, the file is only written with explicit human consent.
    if not _approval_gate(summary):
        return "Save cancelled by the user; the itinerary was NOT written."

    try:
        # Timestamped filename avoids clobbering previous itineraries and gives a
        # natural chronological order.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = _outputs_dir() / f"itinerary_{stamp}.md"
        path.write_text(summary, encoding="utf-8")
        return f"Itinerary saved to {path}."
    except OSError as exc:
        return f"Failed to save itinerary: {exc}"


# The public tool list. The agent binds exactly these, and the model chooses
# among them. Keeping it as one named list means graph.py, the stub, and tests
# all agree on the tool set.
TOOLS = [
    get_weather,
    get_country_info,
    convert_currency,
    get_public_holidays,
    get_destination_highlights,
    save_itinerary,
]

# Tools that change the world and therefore require human approval before they
# run. Used by the CLI's human-in-the-loop gate.
ACTION_TOOL_NAMES = {"save_itinerary"}
