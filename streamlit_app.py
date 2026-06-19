"""Streamlit chat UI for the Trip Planner Agent.

WHY a chat (and not a form): the agent is *conversational* — it has multi-turn
memory ("make it cheaper", "add a day", "save it"), so a chat is the natural
surface. This UI is a thin presentation layer over the SAME graph the CLI uses:
no agent logic lives here. It adds three things worth seeing:
  1. the conversation, with memory across turns (one thread_id per session);
  2. the agent's TOOL CALLS rendered inline, so you can watch it choose tools;
  3. a web-appropriate human-in-the-loop control for the one action that writes
     to disk (save_itinerary).

Run it:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Make the src/ layout importable (same trick as run.py).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from trip_agent import tools as agent_tools
from trip_agent.config import get_settings
from trip_agent.graph import build_graph

# Reuse the exact display helpers the CLI uses (single source of truth for
# flattening provider-specific message content and formatting tool calls).
from run import content_to_text, _format_tool_call

st.set_page_config(page_title="Smart Trip Planner Agent", page_icon="🧭", layout="centered")


# --------------------------------------------------------------------------- #
# Session state — Streamlit reruns the whole script on every interaction, so we
# keep the compiled graph (and its memory) and the visible history in
# st.session_state so they survive reruns.
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    st.session_state.setdefault("history", [])  # [{role, text, trace}]
    st.session_state.setdefault("thread_seq", 0)
    st.session_state.setdefault("last_plan", None)
    st.session_state.setdefault("session_trace", [])  # whole-session reasoning path


def _thread_id() -> str:
    # A new conversation bumps the sequence -> new thread_id -> fresh memory.
    return f"streamlit-{st.session_state.thread_seq}"


def _get_app(provider: str):
    """Build (and cache) the graph for the chosen provider.

    Rebuilds only when the provider changes, so the MemorySaver — and therefore
    the conversation memory — persists across reruns.
    """
    if st.session_state.get("app_provider") != provider or "app" not in st.session_state:
        os.environ["LLM_PROVIDER"] = provider
        try:
            st.session_state.app = build_graph(settings=get_settings())
            st.session_state.app_provider = provider
            st.session_state.pop("app_error", None)
        except Exception as exc:  # missing key, etc. -> show a friendly message
            st.session_state.app = None
            st.session_state.app_error = str(exc)
    return st.session_state.get("app")


def _run_turn(app, text: str):
    """Stream one turn through the graph.

    Returns (final_text, trace_lines, steps): `trace_lines` are markdown for the
    UI expander; `steps` is the structured reasoning path (tool calls + results)
    used for the downloadable JSON trace.
    """
    config = {"configurable": {"thread_id": _thread_id()}}
    final_text = ""
    trace: list[str] = []
    steps: list[dict] = []
    for chunk in app.stream(
        {"messages": [HumanMessage(content=text)]}, config=config, stream_mode="updates"
    ):
        for _node, update in chunk.items():
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    if message.tool_calls:
                        for call in message.tool_calls:
                            trace.append(f"🔧 **call** `{_format_tool_call(call)}`")
                            steps.append(
                                {"type": "tool_call", "name": call.get("name"),
                                 "args": call.get("args")}
                            )
                    elif message.content:
                        final_text = content_to_text(message.content)
                elif isinstance(message, ToolMessage):
                    result = content_to_text(message.content)
                    trace.append(f"📡 **result** — {result}")
                    steps.append(
                        {"type": "tool_result", "name": message.name, "content": result}
                    )
    return final_text, trace, steps


def _force_save(summary: str, auto_save: bool) -> str:
    """Explicit, human-clicked save (the web equivalent of the CLI y/N)."""
    agent_tools.set_approval_gate(lambda _s: True)
    try:
        return agent_tools.save_itinerary.invoke({"summary": summary})
    finally:
        # Restore the chat-time policy (agent may or may not auto-save).
        agent_tools.set_approval_gate(lambda _s: bool(auto_save))


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
_init_state()

st.title("🧭 Smart Trip Planner Agent")
st.caption(
    "A LangGraph tool-calling agent — the **LLM decides** which travel tools to "
    "call (weather, country facts, currency) and grounds every fact in the result."
)

with st.sidebar:
    st.header("⚙️ Settings")
    default_provider = os.getenv("LLM_PROVIDER", "gemini")
    options = ["gemini", "groq", "stub"]
    provider = st.selectbox(
        "LLM provider",
        options,
        index=options.index(default_provider) if default_provider in options else 0,
        help="stub = keyless offline demo. gemini/groq need a key in .env.",
    )

    # Human-in-the-loop control. Default OFF = the agent CANNOT silently write
    # files; the human must click the Save button below. This is the Responsible-
    # AI guard for the only world-changing action.
    auto_save = st.checkbox(
        "Let the agent save files on its own",
        value=False,
        help="Off (recommended) = human-in-the-loop: nothing is written to disk "
        "unless you click 'Approve & save' below.",
    )
    # Apply the gate every run, before any agent turn executes.
    agent_tools.set_approval_gate(lambda _s: bool(auto_save))

    st.divider()
    st.subheader("💾 Save the plan")
    if st.session_state.last_plan:
        if st.button("Approve & save last plan", use_container_width=True):
            result = _force_save(st.session_state.last_plan, auto_save)
            st.success(result)
    else:
        st.caption("Ask for a plan first, then approve it here.")

    st.divider()
    st.subheader("🧭 Reasoning trace")
    # The web equivalent of the CLI's --trace: download the WHOLE session's
    # reasoning path (every turn's tool calls + results + answer) as one JSON.
    if st.session_state.session_trace:
        trace_doc = {
            "provider": provider,
            "thread": _thread_id(),
            "turns": st.session_state.session_trace,
        }
        st.download_button(
            f"⬇️ Download session trace ({len(st.session_state.session_trace)} turns)",
            data=json.dumps(trace_doc, ensure_ascii=False, indent=2),
            file_name="trace.json",
            mime="application/json",
            use_container_width=True,
        )
    else:
        st.caption("Ask something first to capture a trace.")

    st.divider()
    if st.button("🧹 New conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_plan = None
        st.session_state.session_trace = []
        st.session_state.thread_seq += 1  # fresh memory thread
        st.rerun()

    st.divider()
    st.caption(
        "Try: *“4 days in Italy in March with 500 USD”*, then *“make it cheaper”*, "
        "then *“save it”*."
    )

    st.divider()
    # Attribution: these free APIs ask for credit in the product that uses them.
    st.caption(
        "Data: weather & climate by [Open-Meteo](https://open-meteo.com), rates by "
        "[ExchangeRate-API](https://www.exchangerate-api.com), holidays by "
        "[Nager.Date](https://date.nager.at), guides from "
        "[Wikivoyage](https://en.wikivoyage.org)."
    )

app = _get_app(provider)
if app is None:
    st.error(
        f"Could not start the **{provider}** provider: "
        f"{st.session_state.get('app_error', 'unknown error')}\n\n"
        "Tip: switch to **stub** in the sidebar for a keyless demo, or add the "
        "provider's key to `.env`."
    )

# Replay the conversation so far.
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])
        if msg.get("trace"):
            with st.expander("🔧 tools the agent used"):
                for line in msg["trace"]:
                    st.markdown(line)

# Handle a new message.
prompt = st.chat_input("Ask about a trip…")
if prompt and app is not None:
    st.session_state.history.append({"role": "user", "text": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking… (the agent is choosing and calling tools)"):
            try:
                final_text, trace, steps = _run_turn(app, prompt)
            except Exception as exc:  # noqa: BLE001 - surface errors in the UI
                final_text, trace, steps = f"⚠️ The agent hit a problem: {exc}", [], []
        if trace:
            with st.expander("🔧 tools the agent used", expanded=True):
                for line in trace:
                    st.markdown(line)
        st.markdown(final_text or "_(no answer produced)_")

    st.session_state.history.append(
        {"role": "assistant", "text": final_text, "trace": trace}
    )
    if final_text:
        st.session_state.last_plan = final_text
    # Accumulate the whole session's reasoning path (one trace for the chat, not
    # one per message), mirroring the CLI's --trace behaviour.
    st.session_state.session_trace.append(
        {
            "turn": len(st.session_state.session_trace) + 1,
            "query": prompt,
            "steps": steps,
            "final_answer": final_text,
        }
    )

    # Rerun so the sidebar re-renders with the new plan available (the sidebar is
    # drawn at the top of the script, before this turn set last_plan — without a
    # rerun the "Approve & save" button would lag one interaction behind).
    st.rerun()
