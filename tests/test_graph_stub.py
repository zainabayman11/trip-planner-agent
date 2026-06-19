"""Integration tests for the agent graph, driven by the deterministic stub LLM.

These prove the whole loop works WITHOUT a real model or network:
- the agent emits tool calls, the tools run, the agent reasons over results, and
  the graph TERMINATES with a final answer;
- the safety cap stops a misbehaving (always-tool-calling) model.

The travel tools' HTTP layer is mocked (canned JSON) via patch_get.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from trip_agent.config import Settings
from trip_agent.graph import build_graph
from trip_agent.stub_llm import build_stub_llm

# Self-contained canned payloads (kept here so this file has no cross-test-file
# import dependency — robust under any pytest import mode).
ALL_ROUTES = {
    "githubusercontent.com": [
        {
            "name": {"common": "Italy", "official": "Italian Republic"},
            "capital": ["Rome"],
            "currencies": {"EUR": {"name": "Euro", "symbol": "E"}},
            "languages": {"ita": "Italian"},
            "region": "Europe",
            "subregion": "Southern Europe",
            "altSpellings": ["IT", "Italia"],
        },
        {
            "name": {"common": "Japan", "official": "Japan"},
            "capital": ["Tokyo"],
            "currencies": {"JPY": {"name": "Japanese yen", "symbol": "Y"}},
            "languages": {"jpn": "Japanese"},
            "region": "Asia",
            "subregion": "Eastern Asia",
            "altSpellings": ["JP", "Nippon"],
        },
    ],
    "open.er-api.com": {
        "result": "success",
        "base_code": "USD",
        "rates": {"EUR": 0.9, "JPY": 150.0},
    },
    "geocoding-api": {
        "results": [
            {"latitude": 41.9, "longitude": 12.5, "name": "Rome", "country": "Italy"}
        ]
    },
    "api.open-meteo.com/v1/forecast": {
        "daily": {
            "time": ["2026-03-01", "2026-03-02"],
            "temperature_2m_max": [20.0, 22.0],
            "temperature_2m_min": [10.0, 12.0],
            "precipitation_sum": [0.0, 3.0],
        }
    },
    "date.nager.at": [
        {"date": "2026-01-01", "name": "New Year's Day", "global": True},
        {"date": "2026-04-05", "name": "Easter Sunday", "global": True},
    ],
    "en.wikivoyage.org": {
        "type": "standard",
        "title": "Rome",
        "extract": "Rome is the capital of Italy, famed for the Colosseum.",
        "content_urls": {"desktop": {"page": "https://en.wikivoyage.org/wiki/Rome"}},
    },
}


def _settings(provider: str = "stub", max_iters: int = 8) -> Settings:
    return Settings(
        provider=provider,
        groq_model="x",
        gemini_model="y",
        groq_api_key=None,
        google_api_key=None,
        max_tool_iterations=max_iters,
        http_timeout=15,
        max_http_retries=0,
    )


def _invoke(app, text: str, thread: str = "t1"):
    return app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}},
    )


def _tool_call_names(messages) -> list[str]:
    names = []
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls or []:
                names.append(call["name"])
    return names


# --------------------------------------------------------------------------- #
# Happy path: the stub drives a full country -> currency -> weather -> answer run
# --------------------------------------------------------------------------- #
def test_stub_graph_calls_tools_and_terminates(patch_get):
    patch_get(ALL_ROUTES)
    app = build_graph(llm=build_stub_llm(), settings=_settings())

    result = _invoke(app, "4 days in Italy in March with 500 USD")
    messages = result["messages"]

    # The agent actually used the tools (this is the "it's an agent" assertion).
    # The stub exercises ALL the read tools, so the keyless demo shows them all.
    called = _tool_call_names(messages)
    assert "get_country_info" in called
    assert "convert_currency" in called
    assert "get_weather" in called
    assert "get_public_holidays" in called
    assert "get_destination_highlights" in called

    # Tools really executed (ToolMessages came back).
    assert any(isinstance(m, ToolMessage) for m in messages)

    # The graph TERMINATED: the last message is an AI answer with no further
    # tool calls, and it is grounded (mentions the tool-derived facts).
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert "EUR" in last.content  # quoted from the currency/country tool output


def test_stub_graph_is_deterministic(patch_get):
    # Same input -> same tool-call sequence. Important for testability.
    patch_get(ALL_ROUTES)
    app1 = build_graph(llm=build_stub_llm(), settings=_settings())
    app2 = build_graph(llm=build_stub_llm(), settings=_settings())
    seq1 = _tool_call_names(_invoke(app1, "trip to Japan", "a")["messages"])
    seq2 = _tool_call_names(_invoke(app2, "trip to Japan", "b")["messages"])
    assert seq1 == seq2 == [
        "get_country_info",
        "convert_currency",
        "get_weather",
        "get_public_holidays",
        "get_destination_highlights",
    ]


def _tool_calls_with_args(messages) -> dict:
    """Collect {tool_name: args_dict} from every AI tool call in the trace."""
    out = {}
    for m in messages:
        if isinstance(m, AIMessage):
            for call in m.tool_calls or []:
                out[call["name"]] = call["args"]
    return out


def test_stub_passes_correct_tool_args(patch_get):
    # It's not enough that the right TOOLS were called — the ARGUMENTS must be
    # right too. For "Italy ... 500 USD" we expect convert_currency to convert
    # 500 USD into the currency the country tool implies (EUR).
    patch_get(ALL_ROUTES)
    app = build_graph(llm=build_stub_llm(), settings=_settings())
    calls = _tool_calls_with_args(
        _invoke(app, "4 days in Italy with 500 USD")["messages"]
    )

    assert calls["get_country_info"]["country"] == "Italy"
    assert calls["convert_currency"]["amount"] == 500.0
    assert calls["convert_currency"]["from_currency"] == "USD"
    assert calls["convert_currency"]["to_currency"] == "EUR"
    assert calls["get_weather"]["days"] == 4
    # The new tools are wired with the right derived args too.
    assert calls["get_public_holidays"]["country_code"] == "IT"  # ISO from the country
    assert calls["get_destination_highlights"]["city"] == "Rome"


def test_multiturn_memory_persists(patch_get):
    # The checkpointer must remember turn 1 when turn 2 arrives on the SAME
    # thread. We assert turn 2's state still contains turn 1's human message.
    patch_get(ALL_ROUTES)
    app = build_graph(llm=build_stub_llm(), settings=_settings())

    _invoke(app, "Plan 4 days in Italy with 500 USD", thread="mem-1")
    turn2 = _invoke(app, "make it cheaper", thread="mem-1")

    human_texts = [m.content for m in turn2["messages"] if isinstance(m, HumanMessage)]
    # Both turns are present -> memory persisted across the two invocations.
    assert "Plan 4 days in Italy with 500 USD" in human_texts
    assert "make it cheaper" in human_texts

    # And a DIFFERENT thread starts empty (no leakage between sessions).
    other = _invoke(app, "Plan a trip to Japan", thread="mem-2")
    other_humans = [m.content for m in other["messages"] if isinstance(m, HumanMessage)]
    assert "Plan 4 days in Italy with 500 USD" not in other_humans


# --------------------------------------------------------------------------- #
# Safety: the iteration cap stops a runaway model
# --------------------------------------------------------------------------- #
class AlwaysToolModel(BaseChatModel):
    """A pathological model that ALWAYS asks for another tool call.

    Without a cap this would loop forever. We use it to prove the cap forces
    termination — a production-safety property worth testing explicitly.
    """

    @property
    def _llm_type(self) -> str:
        return "always-tool"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "AlwaysToolModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        n = sum(1 for m in messages if isinstance(m, ToolMessage))
        msg = AIMessage(
            content="",
            tool_calls=[
                {"name": "get_country_info", "args": {"country": "Italy"}, "id": f"c{n}"}
            ],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_multiturn_save_with_human_approval(patch_get, tmp_path, monkeypatch):
    # Demonstrates THREE things at once through the real graph:
    #   1. multi-turn memory (same thread_id remembers turn 1's plan),
    #   2. the agent calling the save_itinerary ACTION tool,
    #   3. the human-in-the-loop gate allowing the write.
    patch_get(ALL_ROUTES)
    monkeypatch.setattr("trip_agent.tools._outputs_dir", lambda: tmp_path)
    # conftest already installs an auto-approve gate.

    app = build_graph(llm=build_stub_llm(), settings=_settings())
    _invoke(app, "4 days in Italy with 500 USD", thread="trip-1")  # turn 1: plan
    result = _invoke(app, "great, save it", thread="trip-1")  # turn 2: save

    called = _tool_call_names(result["messages"])
    assert "save_itinerary" in called
    files = list(tmp_path.glob("itinerary_*.md"))
    assert len(files) == 1
    saved = files[0].read_text(encoding="utf-8")
    assert "Trip to Italy" in saved and "EUR" in saved  # grounded content


def test_multiturn_save_blocked_by_human(patch_get, tmp_path, monkeypatch):
    # Same flow, but the human declines: NOTHING is written (Responsible AI).
    patch_get(ALL_ROUTES)
    monkeypatch.setattr("trip_agent.tools._outputs_dir", lambda: tmp_path)
    monkeypatch.setattr("trip_agent.tools._approval_gate", lambda summary: False)

    app = build_graph(llm=build_stub_llm(), settings=_settings())
    _invoke(app, "4 days in Italy with 500 USD", thread="trip-2")
    result = _invoke(app, "save it please", thread="trip-2")

    assert list(tmp_path.glob("itinerary_*.md")) == []
    assert "cancelled" in result["messages"][-1].content.lower()


def test_iteration_cap_forces_termination(patch_get):
    patch_get(ALL_ROUTES)
    cap = 3
    app = build_graph(llm=AlwaysToolModel(), settings=_settings(max_iters=cap))

    result = _invoke(app, "loop forever please")
    messages = result["messages"]

    # The model wanted to loop forever, but we made exactly `cap` tool-call
    # rounds and then stopped.
    rounds = sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)
    assert rounds == cap

    # And the final message is a clean, tool-free answer (the safety valve).
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
