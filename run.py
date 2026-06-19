"""Command-line entry point for the Trip Planner Agent.

Run a keyless offline demo:
    python run.py --stub --query "4 days in Italy in March with 500 USD"

Run for real (needs a free key in .env):
    python run.py --query "Plan a weekend in Tokyo with a 1000 USD budget"

Then keep chatting in the same session for multi-turn memory:
    > make it cheaper
    > add a day

WHY a streaming CLI: we print each tool call and its result as it happens, so a
you can SEE the agent loop — the LLM choosing tools, the tools running, the
LLM reasoning over the results — instead of just a final blob of text. That
visibility is the whole point of the demo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Make the src/ layout importable when running this file directly
# (`python run.py`). Tests rely on pyproject's pythonpath instead.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from trip_agent.config import get_settings  # noqa: E402
from trip_agent.graph import build_graph  # noqa: E402
from trip_agent.tools import set_approval_gate  # noqa: E402


def _format_tool_call(call: dict) -> str:
    """Render a tool call like get_weather(city='Rome', days=4) for the console."""
    args = ", ".join(f"{k}={v!r}" for k, v in (call.get("args") or {}).items())
    return f"{call.get('name')}({args})"


def content_to_text(content) -> str:
    """Flatten a message's content to plain text.

    WHY: different providers return AIMessage.content in different shapes. Groq
    and the stub return a plain string, but Gemini returns a LIST of content
    blocks (e.g. [{"type": "text", "text": "..."}]). Treating that list as a
    string blows up with "can only concatenate str (not list) to str", so we
    normalise here in one place.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(block.get("text") or block.get("content") or "")
        return "".join(parts)
    return str(content)


def interactive_approval_gate(summary: str) -> bool:
    """Human-in-the-loop gate (Phase 1): show the plan, ask before saving.

    Installed into the tool layer via set_approval_gate(). This is our
    Responsible-AI guard against silent, irreversible actions: the agent can
    *propose* a save, but a human must type 'y' before anything is written.
    """
    print("\n" + "=" * 70)
    print("PROPOSED ITINERARY (pending your approval):\n")
    print(summary)
    print("=" * 70)
    answer = input("Save this itinerary? [y/N]: ").strip().lower()
    return answer == "y"


def run_turn(app, user_text: str, thread_id: str) -> tuple[str, list[dict]]:
    """Send one user message through the graph and stream the trace to stdout.

    We use stream_mode="updates" so we get one chunk per node execution: the
    'agent' node tells us what the LLM decided (tool calls or a final answer),
    and the 'tools' node tells us what the tools returned.

    Returns (final_text, steps) where `steps` is the structured reasoning path
    (tool calls + results, in order) — handy for the optional --trace export.
    """
    # The thread_id is what ties turns together in the checkpointer, giving the
    # agent memory of the earlier plan when you say "make it cheaper".
    config = {"configurable": {"thread_id": thread_id}}

    final_text = ""
    steps: list[dict] = []
    for chunk in app.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, update in chunk.items():
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    # The LLM either asked for tools or produced the answer.
                    if message.tool_calls:
                        for call in message.tool_calls:
                            print(f"  [tool call] {_format_tool_call(call)}")
                            steps.append(
                                {"type": "tool_call", "name": call.get("name"),
                                 "args": call.get("args")}
                            )
                    elif message.content:
                        final_text = content_to_text(message.content)
                elif isinstance(message, ToolMessage):
                    # The result the tool handed back to the model.
                    result = content_to_text(message.content)
                    print(f"  [tool result] {result}")
                    steps.append(
                        {"type": "tool_result", "name": message.name, "content": result}
                    )

    print("\nAGENT:\n" + (final_text or "(no final answer produced)") + "\n")
    return final_text, steps


def write_session_trace(turns: list[dict], provider: str, thread_id: str) -> str:
    """Persist the WHOLE session's reasoning path to one outputs/trace_*.json.

    WHY one file per session (not per turn): a saved trace is most useful as the
    full conversation — every turn's tool calls + results + answer in order — so
    you can audit or *show* the agent's reasoning path for the whole chat at once.
    Called once when the session ends.
    """
    outputs = Path(__file__).resolve().parent / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    path = outputs / f"trace_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "provider": provider,
        "thread": thread_id,
        "turns": turns,  # [{turn, query, steps:[tool_call/tool_result...], final_answer}]
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Trip Planner Agent (LangGraph tool-calling agent)."
    )
    parser.add_argument(
        "-q", "--query", help="An initial trip question to ask the agent."
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "gemini", "stub"],
        help="Override LLM_PROVIDER for this run.",
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Shortcut for --provider stub (keyless, offline LLM demo).",
    )
    parser.add_argument(
        "--thread",
        default="cli-session",
        help="Thread id for multi-turn memory (reuse it to continue a chat).",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Save each turn's reasoning path (tool calls + results) to "
        "outputs/trace_<timestamp>.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # CLI flags win over .env, but we set them via the environment so there is a
    # single resolution path (get_settings) — no special-casing downstream.
    if args.stub:
        os.environ["LLM_PROVIDER"] = "stub"
    elif args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    settings = get_settings()

    # Wire the human-in-the-loop gate into the tool layer for this CLI session.
    set_approval_gate(interactive_approval_gate)

    try:
        app = build_graph(settings=settings)
    except RuntimeError as exc:
        # e.g. provider chosen but no API key. Fail with a helpful message
        # instead of a stack trace.
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    print("=" * 70)
    print("Smart Trip Planner Agent")
    print(f"  provider : {settings.provider}")
    print(f"  thread   : {args.thread}")
    print("  Type your trip question. Commands: 'exit' or 'quit' to leave.")
    print("=" * 70)

    # First turn can be seeded from --query; afterwards we read from stdin.
    # With --trace we collect EVERY turn and write one combined file on exit.
    session_trace: list[dict] = []
    pending = args.query
    while True:
        if pending is not None:
            user_text = pending
            pending = None
            print(f"\nYOU: {user_text}")
        else:
            try:
                user_text = input("\nYOU: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break

        try:
            final_text, steps = run_turn(app, user_text, args.thread)
            if args.trace:
                session_trace.append(
                    {
                        "turn": len(session_trace) + 1,
                        "query": user_text,
                        "steps": steps,
                        "final_answer": final_text,
                    }
                )
        except Exception as exc:  # noqa: BLE001 - top-level CLI guard
            # A single bad turn shouldn't kill the whole session.
            print(f"  [error] The agent hit a problem: {exc}")

    # Session over: write the whole conversation's trace as ONE file.
    if args.trace and session_trace:
        path = write_session_trace(session_trace, settings.provider, args.thread)
        print(f"\n[trace saved] {path}")
    print("Goodbye!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
