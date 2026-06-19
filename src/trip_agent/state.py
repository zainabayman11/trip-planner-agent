"""The agent's graph state.

WHY a TypedDict with a reducer instead of a plain list?
LangGraph passes the state between nodes. Each node returns a *partial* update,
and LangGraph merges it into the running state using a "reducer". For chat
agents the state is the conversation, and we never want a node to overwrite the
whole history — we want to APPEND. `add_messages` is exactly that reducer: it
appends new messages (and is smart about message IDs, de-duplication, and
converting dicts to Message objects). This is the backbone of the ReAct loop:
the agent appends an AIMessage (maybe with tool calls), the tools node appends
ToolMessages, the agent appends its next turn, and so on.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class State(TypedDict):
    """Shared state flowing through the graph.

    `messages` is the full conversation. `Annotated[list, add_messages]` tells
    LangGraph: "when a node returns `messages`, append them rather than replace".
    """

    messages: Annotated[list, add_messages]
