"""The agent graph: a ReAct tool-calling loop in LangGraph.

THE KEY IDEA: this is an *agent*, not a *workflow*.
We do NOT hard-code "first get weather, then currency, then country". We expose
tools and let the LLM decide which to call, in what order, and when to stop. The
graph just wires up that decision loop.

The loop (ReAct = Reason + Act):

        ┌─────────────────────────────┐
        │            START            │
        └──────────────┬──────────────┘
                       ▼
                ┌────────────┐   has tool calls?
                │   agent    │ ─────────────────► tools ──┐
                │ (the LLM)  │ ◄──────────────────────────┘
                └─────┬──────┘   (LLM sees results, decides again)
                      │ no tool calls
                      ▼
                     END

`tools_condition` is the branch: it inspects the agent's last message. If the
LLM asked for tool calls -> go to the `tools` node; otherwise -> END. The
`tools` node runs the requested tools and appends their results, then we loop
back to the agent so it can reason over those results. That repetition is the
entire ReAct pattern.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import SYSTEM_PROMPT, Settings, get_settings
from .llm import build_llm
from .state import State
from .tools import TOOLS


def build_graph(
    llm: BaseChatModel | None = None,
    settings: Settings | None = None,
    checkpointer: MemorySaver | None = None,
):
    """Build and compile the agent graph.

    Args:
        llm: A chat model. Tests inject the stub here; run.py lets it default.
        settings: Config snapshot (for the iteration cap). Defaults to env.
        checkpointer: Memory backend keyed by thread_id, enabling multi-turn
            follow-ups like "make it cheaper". Defaults to in-process MemorySaver.

    Returns:
        A compiled LangGraph app you call with `.invoke(...)` / `.stream(...)`.
    """
    settings = settings or get_settings()
    llm = llm or build_llm(settings)

    # bind_tools teaches the model the JSON schema of each tool (from the
    # function signature + docstring) so it can emit valid tool calls. This is
    # the line that turns a plain chat model into a tool-calling agent.
    llm_with_tools = llm.bind_tools(TOOLS)

    max_iters = settings.max_tool_iterations

    def agent_node(state: State) -> dict:
        """The 'reason' step: the LLM looks at the conversation and decides."""
        messages = state["messages"]

        # --- Iteration cap (cost/safety guard) ---------------------------- #
        # We count tool-calling rounds SINCE THE LAST HUMAN MESSAGE, so the cap
        # is per user request and doesn't erode across a long multi-turn chat.
        last_human = max(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            default=-1,
        )
        rounds_this_turn = sum(
            1
            for m in messages[last_human + 1 :]
            if isinstance(m, AIMessage) and m.tool_calls
        )

        if rounds_this_turn >= max_iters:
            # Safety valve: force a final answer with NO tools bound, so the loop
            # is guaranteed to terminate instead of looping forever (runaway cost).
            forced = (
                [SystemMessage(content=SYSTEM_PROMPT)]
                + messages
                + [
                    SystemMessage(
                        content=(
                            "You have reached the tool-call limit. Answer now "
                            "using only the information already gathered. Do not "
                            "call any more tools."
                        )
                    )
                ]
            )
            response = llm.invoke(forced)  # base model: tools are NOT bound
            if getattr(response, "tool_calls", None):
                # Defensive: strip any stray tool calls so we definitely end.
                response = AIMessage(
                    content=response.content or "Reached the tool-call limit."
                )
            return {"messages": [response]}

        # --- Normal path -------------------------------------------------- #
        # We prepend the system prompt at invoke time rather than storing it in
        # state: this guarantees the policy is always present and is never
        # duplicated in the persisted history by the add_messages reducer.
        response = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)
        return {"messages": [response]}

    # ToolNode is the 'act' step: it reads the tool calls from the last AI
    # message, runs the matching @tool functions, and appends ToolMessages with
    # their results. We pass the same TOOLS the model was bound to.
    graph = StateGraph(State)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))

    graph.add_edge(START, "agent")
    # The conditional edge IS the agentic decision point. tools_condition returns
    # "tools" if the LLM emitted tool calls, else END.
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    # After tools run, always return to the agent so it can reason over results.
    graph.add_edge("tools", "agent")

    # The checkpointer persists state per thread_id, which is what makes
    # follow-up turns ("add a day", "make it cheaper") remember the prior plan.
    checkpointer = checkpointer or MemorySaver()
    return graph.compile(checkpointer=checkpointer)
