"""A deterministic, offline fake chat model.

WHY this exists:
- Anyone can run the FULL agent loop — the LLM deciding to call tools, the
  tools running, the LLM seeing results and deciding again — with NO API key and
  NO LLM network call. The travel tools still hit the real free APIs.
- Tests get a predictable "model" so we can assert on the exact tool-calling
  trace without mocking an HTTP LLM endpoint or paying for tokens.

WHAT it is NOT: it does not reason. It follows a FIXED script that exercises ALL
the read tools (country -> currency -> weather -> public holidays -> destination
highlights -> final answer), so the keyless --stub demo shows the agent's full
power. Arguments are extracted from the user's query with tiny, transparent
heuristics (no real NLP), with safe fallbacks. Swap LLM_PROVIDER to groq/gemini
for genuine reasoning.

HOW it stays in step with the loop: on each turn it counts how many ToolMessages
are already in the conversation. That count is the index into the script — turn
0 emits the first tool call, turn 1 the second, and so on. After the script is
exhausted it emits a final text answer synthesised from the tool outputs. This
is why it needs no internal mutable state and is perfectly deterministic.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from datetime import datetime

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

# A tiny country -> (currency code, representative city, ISO 3166 code) map. Just
# enough for a believable, deterministic demo without bundling a full dataset.
# The ISO code lets the stub call get_public_holidays. Unknown countries fall
# back to the defaults below.
_COUNTRY_HINTS: dict[str, tuple[str, str, str]] = {
    "italy": ("EUR", "Rome", "IT"),
    "france": ("EUR", "Paris", "FR"),
    "spain": ("EUR", "Madrid", "ES"),
    "germany": ("EUR", "Berlin", "DE"),
    "japan": ("JPY", "Tokyo", "JP"),
    "egypt": ("EGP", "Cairo", "EG"),
    "united kingdom": ("GBP", "London", "GB"),
    "uk": ("GBP", "London", "GB"),
    "england": ("GBP", "London", "GB"),
    "united states": ("USD", "New York", "US"),
    "usa": ("USD", "New York", "US"),
    "canada": ("CAD", "Toronto", "CA"),
    "australia": ("AUD", "Sydney", "AU"),
    "india": ("INR", "New Delhi", "IN"),
    "turkey": ("TRY", "Istanbul", "TR"),
    "greece": ("EUR", "Athens", "GR"),
}

_DEFAULT_COUNTRY = "Italy"
_DEFAULT_CITY = "Rome"
_DEFAULT_DST_CURRENCY = "EUR"
_DEFAULT_ISO = "IT"
_DEFAULT_AMOUNT = 500.0
_DEFAULT_FROM_CURRENCY = "USD"
_DEFAULT_DAYS = 4


def _is_save_result(content: Any) -> bool:
    """True if a ToolMessage content looks like save_itinerary's output.

    Used to tell "plan" tool results apart from "save" tool results when the
    stub decides what to do next.
    """
    text = str(content)
    return text.startswith("Itinerary saved") or text.startswith("Save cancelled")


def _first_human_query(messages: list[BaseMessage]) -> str:
    """Concatenate all human turns so we can extract trip parameters from them."""
    return " ".join(
        str(m.content) for m in messages if isinstance(m, HumanMessage)
    ).lower()


def _extract_params(messages: list[BaseMessage]) -> dict[str, Any]:
    """Best-effort, deterministic extraction of trip parameters from the query.

    These are intentionally simple regex/keyword rules. The goal is a relevant
    demo, not robust NLP — that is exactly what a real LLM provider is for.
    """
    text = _first_human_query(messages)

    # Country: first known country name that appears in the query.
    country = _DEFAULT_COUNTRY
    city = _DEFAULT_CITY
    dst_currency = _DEFAULT_DST_CURRENCY
    iso = _DEFAULT_ISO
    for name, (code, repr_city, iso_code) in _COUNTRY_HINTS.items():
        if name in text:
            country = name.title()
            city = repr_city
            dst_currency = code
            iso = iso_code
            break

    # Amount + source currency: a budget looks like "500 USD", "$500", or
    # "500 dollars". We deliberately match a number that is ATTACHED to a
    # currency token, so "4 days" is never mistaken for the budget. Only if no
    # money-shaped token exists do we fall back to the default amount.
    amount = _DEFAULT_AMOUNT
    from_currency = _DEFAULT_FROM_CURRENCY
    _CUR_WORDS = "usd|eur|gbp|jpy|egp|cad|aud|inr|try|dollars?|euros?|pounds?"
    money = (
        # "500 USD" / "500 dollars"
        re.search(rf"(\d[\d,]*(?:\.\d+)?)\s*({_CUR_WORDS})\b", text)
        # "$500" / "€500"
        or re.search(r"([$€£])\s*(\d[\d,]*(?:\.\d+)?)", text)
    )
    if money:
        groups = money.groups()
        # Pull whichever group is the number vs the currency token.
        num = next(g for g in groups if g and g[0].isdigit())
        cur = next(g for g in groups if g and not g[0].isdigit())
        try:
            amount = float(num.replace(",", ""))
        except ValueError:
            amount = _DEFAULT_AMOUNT
        cur = cur.lower()
        if cur in {"$", "dollar", "dollars"}:
            from_currency = "USD"
        elif cur in {"€", "euro", "euros"}:
            from_currency = "EUR"
        elif cur in {"£", "pound", "pounds"}:
            from_currency = "GBP"
        else:
            from_currency = cur.upper()

    # Days: "4 days" / "4-day". Clamp to the weather tool's 1..16 window.
    days = _DEFAULT_DAYS
    days_match = re.search(r"(\d+)\s*[- ]?\s*day", text)
    if days_match:
        days = max(1, min(int(days_match.group(1)), 16))

    # Year for holidays: a 4-digit year in the query, else the current year.
    year_match = re.search(r"\b(20\d\d)\b", text)
    year = int(year_match.group(1)) if year_match else datetime.now().year

    return {
        "country": country,
        "city": city,
        "amount": amount,
        "from_currency": from_currency,
        "to_currency": dst_currency,
        "iso": iso,
        "days": days,
        "year": year,
    }


class StubChatModel(BaseChatModel):
    """A fake chat model that drives the agent loop with a fixed tool script."""

    @property
    def _llm_type(self) -> str:
        return "stub-trip-planner"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "StubChatModel":
        """Accept the tools but ignore their schemas.

        The real providers use this to learn each tool's JSON schema. The stub
        emits a hard-coded script instead, so it just returns itself — meaning
        the graph still calls our `_generate`, keeping the rest of the code
        provider-agnostic (graph.py never knows it's talking to a stub).
        """
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        params = _extract_params(messages)

        # Look only at activity SINCE the latest human message, so each new user
        # turn restarts the stub's little script. This is what lets a follow-up
        # like "save it" behave sensibly in a multi-turn session.
        last_human = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        turn_text = str(messages[last_human].content).lower() if last_human >= 0 else ""
        results_this_turn = [
            m for m in messages[last_human + 1 :] if isinstance(m, ToolMessage)
        ]
        step = len(results_this_turn)

        # Has the agent already produced a plan (in this or an earlier turn)?
        plan_outputs = [
            str(m.content)
            for m in messages
            if isinstance(m, ToolMessage) and not _is_save_result(m.content)
        ]

        # --- Branch A: the user asked to SAVE (human-in-the-loop demo) ------- #
        # Only when there is actually a plan to save and no planning tool has run
        # yet this turn (so "plan X and save it" still plans first).
        if "save" in turn_text and plan_outputs:
            if step >= 1 and _is_save_result(results_this_turn[-1].content):
                # The save tool has run (approved or cancelled): report its result.
                message = AIMessage(content=str(results_this_turn[-1].content))
                return ChatResult(generations=[ChatGeneration(message=message)])
            if step == 0:
                message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "save_itinerary",
                            "args": {"summary": self._itinerary_markdown(plan_outputs, params)},
                            "id": "stub_save",
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=message)])

        # --- Branch B: the normal planning script --------------------------- #
        # Each entry is (tool_name, args). Order reads like real reasoning: learn
        # the country (currency + ISO code) -> convert the budget -> check weather
        # -> note public holidays -> add destination colour. Exercising ALL the
        # read tools means the keyless --stub demo shows the agent's full power.
        plan: list[tuple[str, dict[str, Any]]] = [
            ("get_country_info", {"country": params["country"]}),
            (
                "convert_currency",
                {
                    "amount": params["amount"],
                    "from_currency": params["from_currency"],
                    "to_currency": params["to_currency"],
                },
            ),
            ("get_weather", {"city": params["city"], "days": params["days"]}),
            ("get_public_holidays", {"country_code": params["iso"], "year": params["year"]}),
            ("get_destination_highlights", {"city": params["city"]}),
        ]

        if step < len(plan):
            name, args = plan[step]
            message = AIMessage(
                content="",
                # The id links this request to its ToolMessage result. A stable
                # counter (not a random id) keeps the whole run reproducible.
                tool_calls=[{"name": name, "args": args, "id": f"stub_call_{step}"}],
            )
        else:
            message = AIMessage(content=self._final_answer(results_this_turn, params))

        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _itinerary_markdown(plan_outputs: list[str], params: dict[str, Any]) -> str:
        """Build the Markdown document handed to save_itinerary.

        Grounded by construction: it only contains facts the tools returned.
        """
        bullets = "\n".join(f"- {line}" for line in plan_outputs)
        return (
            f"# {params['days']}-Day Trip to {params['country']}\n\n"
            f"**Budget:** {params['amount']:.0f} {params['from_currency']}\n\n"
            f"## Grounded facts\n{bullets}\n\n"
            "## Suggested shape\n"
            "- Day 1: arrive and settle in\n"
            "- Middle days: landmarks + local food\n"
            "- Keep one flexible day for weather\n"
        )

    @staticmethod
    def _final_answer(results_this_turn: list[BaseMessage], params: dict[str, Any]) -> str:
        """Stitch this turn's tool outputs into a grounded plan.

        Even the stub "grounds" its answer: it quotes back the actual
        ToolMessage contents rather than inventing facts — the same Responsible-
        AI behaviour we ask of the real model.
        """
        tool_outputs = [str(m.content) for m in results_this_turn]
        bullets = "\n".join(f"- {line}" for line in tool_outputs)
        return (
            f"Here is a {params['days']}-day plan for {params['country']} "
            f"(budget {params['amount']:.0f} {params['from_currency']}), grounded "
            f"in live tool data:\n{bullets}\n\n"
            "Suggested shape: arrive and settle on day 1, mix landmark visits "
            "with local food, and keep one flexible day for weather. "
            "Tell me to save this and I'll write it to a file."
        )


def build_stub_llm() -> StubChatModel:
    """Factory mirroring build_llm() so llm.py can stay symmetric."""
    return StubChatModel()
