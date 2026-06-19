# Architecture

A deep-dive into *how* the Trip Planner Agent is built and *why* each decision
was made. If README is the "what", this is the "why".

---

## 1. The problem

Answer a free-form travel question ("4 days in Italy in March with 500 USD") with
**facts, not guesses**: real weather, the real local currency and exchange rate,
real country facts — and let the *model* figure out which facts it needs and how
to fetch them. Then optionally save the plan, but never silently.

The hard part isn't any single API call; it's the **control flow**. We want the
LLM to drive: decide it needs the currency, realise it must first learn Italy's
currency code, then convert, then check the weather, then answer. That is an
**agent**, and LangGraph is the right tool for expressing that loop.

---

## 2. Two distinctions that explain the whole design

### Chain vs. Graph
- A **chain** (classic LangChain) is a straight line: `prompt → LLM → parser`.
  Great for one-shot transforms, but it can't loop or branch on the LLM's output.
- A **graph** (LangGraph) is nodes + edges with **state**, so it can **loop**
  (call tools, come back, call more) and **branch** (tools or finish?). A
  tool-calling agent is inherently a loop of unknown length, so we need a graph.

### Workflow vs. Agent
- A **workflow** hardcodes the steps; *you* decide the order. Predictable, but it
  can't adapt to a question it wasn't scripted for.
- An **agent** exposes tools and lets the **LLM** decide order/arguments/when to
  stop. More flexible, and the right fit when the needed steps depend on the
  question. This project is an agent.

> One-liner: **"LangChain builds the LLM step; LangGraph controls the workflow
> around it."** Here that workflow is a self-directed loop.

---

## 3. State and the reducer

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
```

The entire state is the **conversation**. The magic is the `add_messages`
**reducer**: when a node returns `{"messages": [...]}`, LangGraph **appends**
rather than overwrites. That append-only history is exactly what the ReAct loop
needs:

1. agent appends an `AIMessage` (maybe with `tool_calls`)
2. tools node appends `ToolMessage`s (the results)
3. agent appends its next turn, having *seen* those results
4. … until the agent answers with no tool calls.

Without a reducer, step 2 would clobber step 1 and the model would lose its own
request. The reducer also assigns/dedupes message IDs, which matters once a
checkpointer persists the history.

---

## 4. The nodes

| Node | Responsibility |
|---|---|
| **agent** (`agent_node`) | The "reason" step. Prepends the system prompt, calls `llm_with_tools.invoke(messages)`, returns the model's message. Also enforces the **iteration cap**: if we've looped too many times this turn, it forces a final, tool-free answer so the graph always terminates. |
| **tools** (`ToolNode`) | The "act" step. Reads `tool_calls` off the last AI message, runs the matching `@tool` functions, appends their results as `ToolMessage`s. Prebuilt by LangGraph — we just hand it our tool list. |

**Edges:**
- `START → agent`
- `agent → (tools_condition) → tools | END` — the conditional edge is the
  decision: tools were requested → `tools`; otherwise → `END`.
- `tools → agent` — always loop back so the model can reason over the results.

```mermaid
flowchart LR
    START([START]) --> A[agent]
    A -->|tool_calls present| T[tools]
    A -->|none| E([END])
    T --> A
```

---

## 5. The tool layer

Tools are the agent's hands. Design rules (all visible in
[tools.py](src/trip_agent/tools.py)):

- **The docstring is the API the LLM sees.** `bind_tools` turns each function's
  signature + docstring into a JSON schema the model uses to choose and call it.
  Vague docstrings → bad tool selection, so they're written carefully.
- **Tools never raise.** All network/HTTP/JSON errors are caught and returned as
  a clear *string*. A raised exception would crash the graph; a returned error
  lets the model adapt ("the weather service is down, I'll note that").
- **One HTTP choke point** (`_get_json`) centralises timeouts, error mapping, and
  caching. The cache (keyed by URL+params) avoids duplicate calls within a run.
- **Action tools are gated.** `save_itinerary` routes through a pluggable
  approval gate (human-in-the-loop) before it writes.

---

## 6. The ReAct loop — one real run

```mermaid
sequenceDiagram
    participant U as User
    participant A as agent (LLM)
    participant T as tools node
    participant API as Free APIs

    U->>A: "4 days in Italy, 500 USD"
    A->>T: call get_country_info("Italy")
    T->>API: GET countries dataset
    API-->>T: capital Rome, currency EUR
    T-->>A: ToolMessage(EUR, Rome)
    A->>T: call convert_currency(500, USD, EUR)
    T->>API: GET exchange rates
    API-->>T: 430.66 EUR @ 0.8613
    T-->>A: ToolMessage(rate)
    A->>T: call get_weather("Rome", 4)
    T->>API: GET geocode + forecast
    API-->>T: avg high/low, rainy days
    T-->>A: ToolMessage(weather)
    A-->>U: final plan (grounded, no tools)
```

Notice the model **learned the currency code from tool #1** before it could call
tool #2 correctly. That dependency wasn't scripted by us — the model reasoned it
out. That's the agentic behaviour the project is meant to show.

---

## 7. Design decisions & trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **Gemini (`gemini-2.5-flash`) as default** | Free tier, strong tool-calling, fast. We mitigate variance with a tight system prompt and `temperature=0`. | The free tier is rate-limited (~20 req/day) — fine for a demo, and the stub/`--limit` keep iteration cheap. |
| **Provider-agnostic with lazy imports** | Swap Gemini↔Groq↔stub via one env var; only the chosen SDK must be installed. | A thin factory to maintain — cheap. |
| **Deterministic stub LLM** | Run + test the *entire* loop with no key and no flakiness. | The stub follows a fixed script, not real reasoning (clearly documented). |
| **Iteration cap (per user turn)** | Bounds cost/latency; a buggy model can't loop forever. Counting *since the last human message* keeps the cap from eroding across a long chat. | A genuinely complex request could be cut short; the cap (8) is generous and configurable. |
| **Grounding via system prompt** | Cheapest, most effective anti-hallucination lever for a tool agent: "never invent numbers; use the tools". | Prompt-level control isn't a hard guarantee; tool outputs being the only source of numbers is the real safeguard. |
| **Reply in the user's language** | One system-prompt line makes the agent mirror the user's language (Arabic↔English) — better UX for free. | Only the real LLM honours it; the stub stays English (it's a fixed script). |
| **CLI `y/N` for save (Phase 1)** | Simplest correct HITL: a human approves the exact text before any write. | Approval lives in CLI logic, not the graph — Phase 2 moves it into the graph via `interrupt_before`. |
| **In-memory cache** | Avoids duplicate calls in a single run with ~zero complexity. | Not shared across processes; fine for a single-process CLI. |
| **`src/` layout + pinned requirements** | Clean imports, reproducible installs. | One extra config file (`pyproject.toml`). |

---

## 8. Phase 2 target architecture — MCP

Today the tools live *inside* this process. The natural next step is to expose
them as a **Model Context Protocol (MCP)** server so they're reusable by any MCP
client (this agent, Claude Desktop, Cursor, …). Crucially, **the agent does not
change** — only where the tools come from.

**Today:**

```mermaid
flowchart LR
    Agent[LangGraph agent] -->|in-process @tool| Tools[tools.py]
    Tools --> APIs[(Free APIs)]
```

**Phase 2 (MCP):**

```mermaid
flowchart LR
    subgraph Client
      Agent[LangGraph agent] --> Adapter[langchain-mcp-adapters<br/>MultiServerMCPClient]
    end
    Adapter -->|MCP protocol| Server[FastMCP server<br/>the tools]
    Server --> APIs[(Free APIs)]
    Other[Claude Desktop / Cursor] -->|same MCP server| Server
```

Why it's a small change: the agent already depends only on a *list of tools*, not
on their implementation. `MultiServerMCPClient` produces LangChain tools from the
MCP server; we pass those to `bind_tools(...)` exactly as today. The graph,
state, ReAct loop, memory, and HITL all stay the same. This decoupling — and the
reuse it unlocks — is the main argument for MCP.

Other Phase-2 items (graph-level `interrupt_before` HITL, more tools, FastAPI +
Docker, LangSmith tracing) are listed in the README roadmap and marked in code
with `# PHASE 2:`.
