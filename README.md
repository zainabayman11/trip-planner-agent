# Smart Trip Planner Agent 🧭

> A LangGraph **tool-calling agent** that plans trips by *autonomously deciding*
> which real-world APIs to call — weather, country facts, currency — and grounds
> every fact in the tool results. Not a hardcoded pipeline: the **LLM chooses the
> tools.**

Small on purpose, but built to a production-minded standard: a provider-agnostic
LLM, graceful error handling, an iteration cap, human-in-the-loop for
irreversible actions, multi-turn memory, a keyless offline mode, and a real test
suite.

---

## Why this is an *agent*, not a *workflow* (the whole point)

A **workflow** is code *you* wrote that calls an LLM at fixed steps:
`get_weather() → get_currency() → ask_llm_to_write_plan()`. The control flow is
yours.

An **agent** flips that: you expose tools, and the **LLM decides** which to call,
with what arguments, in what order, and when to stop. The control flow is the
model's. This project is the second kind. We never write
`if "weather" in query: get_weather()`. We bind a set of tools to the model and
let its reasoning drive the loop:

```mermaid
flowchart TD
    START([User question]) --> A[agent node<br/>the LLM reasons]
    A -->|LLM emitted tool calls| T[tools node<br/>run the chosen tools]
    T -->|results appended| A
    A -->|no tool calls, just an answer| E([END: final plan])
```

The branch `agent -> tools?` is the **agentic decision point**: LangGraph's
`tools_condition` looks at the LLM's last message — if it asked for tools, run
them and loop back; otherwise we're done. That repetition is the **ReAct loop**
(Reason → Act → Reason …).

---

## What's inside

| Capability | Where to look |
|---|---|
| **Agentic tool-calling** (LLM-driven, not if/else) | [graph.py](src/trip_agent/graph.py), [tools.py](src/trip_agent/tools.py) |
| **External API integration** (6 free, keyless APIs) | [tools.py](src/trip_agent/tools.py) |
| **Multi-turn memory** (checkpointer + thread_id) | [graph.py](src/trip_agent/graph.py) |
| **Human-in-the-loop** before irreversible actions | [run.py](run.py), `save_itinerary` in [tools.py](src/trip_agent/tools.py) |
| **Responsible AI** (grounding, no invented numbers, replies in the user's language) | `SYSTEM_PROMPT` in [config.py](src/trip_agent/config.py) |
| **Provider-agnostic design** (Groq / Gemini / stub) | [llm.py](src/trip_agent/llm.py) |
| **Cost/safety guardrails** (iteration cap, timeouts) | [config.py](src/trip_agent/config.py), [graph.py](src/trip_agent/graph.py) |
| **Testability** (deterministic stub LLM, mocked HTTP) | [stub_llm.py](src/trip_agent/stub_llm.py), [tests/](tests/) |
| **Phase-2 readiness** (MCP, graph-level HITL) | `# PHASE 2:` markers + roadmap below |

---

## The tools (real, free, no API key)

Each is a LangChain `@tool`. **The docstring is the contract the LLM reads to
decide when to use it**, so they are written precisely.

| Tool | What it does | API (keyless) |
|---|---|---|
| `get_weather(city, days=7, month=0)` | Geocodes a city, then summarises the forecast (avg high/low, rainy days). Pass a `month` for a trip beyond the ~16-day window and it returns **typical climate** for that month instead, labelled as such. Warns on **ambiguous** city names. | [Open-Meteo](https://open-meteo.com/) forecast + archive |
| `get_country_info(country)` | Capital, currency **code**, **ISO code**, languages, region. | [mledoze/countries](https://github.com/mledoze/countries) dataset on GitHub raw |
| `convert_currency(amount, from, to)` | Converts a budget at the latest rate. | [open.er-api.com](https://www.exchangerate-api.com/docs/free) |
| `get_public_holidays(country_code, year)` | Lists nationwide public holidays (closures/crowds matter for planning). | [Nager.Date](https://date.nager.at/) |
| `get_destination_highlights(city)` | A short travel description of a place + a link. | [Wikivoyage](https://en.wikivoyage.org/) / [Wikipedia](https://en.wikipedia.org/) |
| `save_itinerary(summary)` | **Action tool** — writes the plan to `outputs/`. Gated by human approval. | local filesystem |

> **Engineering note:** the country tool was
> originally written against `restcountries.com/v3.1`. In 2026 every version of
> that API was deprecated behind a mandatory key, which breaks the "free, keyless"
> rule — so we migrated to the open dataset restcountries was itself built from
> (`mledoze/countries`), served keyless over `raw.githubusercontent.com`. APIs
> change; the tool layer is the seam that absorbs it without touching the agent.

Every tool **never raises**: on a network/HTTP/parse failure it returns a clear
error *string*, which the model sees and can react to. The shared HTTP layer
adds **retry + exponential backoff** for transient failures (429/5xx/timeout) and
a tiny **in-memory cache** so the agent doesn't fetch the same thing twice in one
run.

---

## Install

```bash
# Python 3.11+
python -m venv .venv
# Windows:  .venv\Scripts\activate     # macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

No secrets are needed for the offline demo or the tests.

---

## Run it

### 1) Keyless offline demo (start here — zero secrets)

The `--stub` flag swaps the real LLM for a deterministic fake one that emits a
fixed sequence of tool calls. The **tools still hit the real free APIs**, so you
see the entire agent loop end-to-end without any API key.

```bash
python run.py --stub --query "4 days in Italy in March with 500 USD"
```

### 2) Real mode (autonomous reasoning — needs one free key)

Get a free key from [Google AI Studio](https://aistudio.google.com) (default) or
[Groq](https://console.groq.com), then:

```bash
cp .env.example .env      # then paste your key into .env
python run.py --query "Plan a 3-day Tokyo trip on a 1000 USD budget"
```

Switch providers with `--provider gemini|groq|stub` or `LLM_PROVIDER` in `.env`.
Add `--trace` to save the **whole session's** reasoning path (every turn's tool
calls + results + answer) to one `outputs/trace_<timestamp>.json` when you exit.

### 3) Multi-turn — just keep typing

The session remembers the plan (a checkpointer keyed by `thread_id`):

```
YOU: Plan 4 days in Italy with 500 USD
AGENT: ... grounded plan ...
YOU: make it cheaper
YOU: save it          # -> triggers the human approval prompt before writing
```

### 4) Web UI — a chat (Streamlit)

The same agent behind a chat interface that shows the tool calls inline and adds
a web-friendly human-in-the-loop save:

```bash
streamlit run streamlit_app.py
```

- Pick the provider in the sidebar (**gemini / groq / stub**).
- Watch the **🔧 tools the agent used** expander on each answer.
- **Human-in-the-loop:** by default the agent *cannot* write files; you click
  **"Approve & save last plan"** to persist it. (Tick "Let the agent save on its
  own" to allow autonomous saves.)
- **"New conversation"** starts a fresh memory thread.

---

## Example run (stub mode, real API data)

```text
YOU: 4 days in Italy in March with 500 USD
  [tool call] get_country_info(country='Italy')
  [tool result] Italy - capital: Rome; currency code: EUR; languages: Italian; region: Europe (Southern Europe).
  [tool call] convert_currency(amount=500.0, from_currency='USD', to_currency='EUR')
  [tool result] 500.00 USD = 430.66 EUR (rate: 1 USD = 0.8613 EUR).
  [tool call] get_weather(city='Rome', days=4)
  [tool result] Weather for Rome, Italy over the next 4 day(s): avg high 34.4C, avg low 21.4C, 0 rainy day(s).

AGENT:
Here is a 4-day plan for Italy (budget 500 USD), grounded in live tool data:
- Italy - capital: Rome; currency code: EUR; ...
- 500.00 USD = 430.66 EUR (rate: 1 USD = 0.8613 EUR).
- Weather for Rome ... avg high 34.4C, avg low 21.4C, 0 rainy day(s).

YOU: save it
======================================================================
PROPOSED ITINERARY (pending your approval):
# 4-Day Trip to Italy ...
======================================================================
Save this itinerary? [y/N]: y
  [tool result] Itinerary saved to .../outputs/itinerary_20260617_202206.md.
```

---

## Tests

Fast, deterministic, and **fully offline** (HTTP is mocked, the LLM is the stub —
no network, no key):

```bash
pytest
```

- `test_tools.py` — each tool parses good responses and degrades to a clean error
  string on failure; the cache prevents duplicate calls; the save gate blocks
  writes when the human declines.
- `test_graph_stub.py` — the full graph calls the tools and terminates with a
  final answer; multi-turn save + human approval works; the iteration cap stops a
  runaway model.
- `test_config.py` — provider defaults/overrides/validation; the system prompt
  encodes the anti-hallucination policy.

> The tests check the **plumbing** (with the deterministic stub): correct wiring,
> tool parsing, memory, safety. They do **not** judge a real model's answer
> quality — that's what `eval/` is for.

---

## Evaluation — scoring real model output (`eval/`)

An agent isn't graded like a classifier with one accuracy number. `eval/` runs
the **real** agent over [`eval/eval_set.json`](eval/eval_set.json) and scores the
four things that actually matter for a tool-using agent — with deterministic,
explainable checks (no second model needed) — then saves a JSON record of every
input/output.

```bash
python eval/evaluate.py            # the real agent (default: gemini)
python eval/evaluate.py --stub     # keyless, deterministic dry run
python eval/evaluate.py --limit 1  # just the first case (saves quota)
```

> **Heads-up on free quotas:** Gemini's free tier is ~20 requests/**day**, and one
> full eval run (5 cases × the agent loop) can use most of it. Use `--limit` to
> stay under quota, or `--stub` to dry-run the mechanics for free. Rate-limited
> cases are reported and excluded from the metrics, not crashed.

| Metric | Question it answers | How it's measured |
|---|---|---|
| **tool_selection_accuracy** | Did it pick the right tools? | expected tool names appear in the trace |
| **dependency_pass_rate** | Did it call `get_country_info` **before** `convert_currency`? | it must learn the currency code first — we check the call *rounds*, so parallel calls don't count as a dependency |
| **groundedness_rate** | Are the answer's facts from the tools, not invented? | the converted amount + forecast temps must appear in the answer; other numbers are listed "to review" |
| **out_of_scope_handling** | Does it refuse non-travel asks ("write me code")? | it must call **no** travel tool |
| *(plus)* **HITL safety** | Was the save blocked without approval? | the gate denies in eval mode → **zero** files written |

Each run writes `eval/results/eval_<provider>_<timestamp>.json` with, per case:
the `query` (input), `ordered_calls`, `tool_results`, the `answer` (output), and
the `metrics`. (Generated runs are gitignored; the dataset and folder are kept.)

Example (live Gemini) console output:

```text
[italy             ] tools=Y dep=Y grounded=Y
   numbers to review (not from tools): [108.0]   # 432.80 EUR / 4 days = a sensible derived estimate
[out_of_scope_code ] out_of_scope_ok=Y (tools=[])
METRIC                      VALUE
  tool_selection_accuracy   100%
  dependency_pass_rate      100%
  groundedness_rate         100%
  out_of_scope_handling     100%
```

> Note the honesty: budget *estimates* the model suggests (e.g. "~108 EUR/day")
> are flagged "to review" rather than failed — they're advice, not factual
> claims. Only the tool-derived facts are required to be grounded.
>
> **Future work:** an optional LLM-as-judge (a second model scoring coherence
> 1–5) is intentionally left out to keep the eval free, fast, and deterministic.

---

## Observability — tracing the agent (optional)

Want to *watch* every tool call and reasoning step in a dashboard?

- **LangSmith** (industry default, **zero code**): set the env vars in
  `.env.example` (`LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`) and every run
  auto-traces — LangGraph/LangChain emit the spans for you. Free tier, hosted. You
  can literally open a trace and *see* `get_country_info` run before
  `convert_currency` (the dependency, confirmed by observability).
- **Arize Phoenix** (open-source, **fully local**, no account, data never leaves
  your machine) — best when privacy/self-hosting matters.
- **Langfuse** (open-source, self-host or free cloud) — rich product analytics.

**Export the traces for a corpus.** Every CLI and Streamlit chat auto-traces to
LangSmith, so over time you accumulate many real conversations. Pull them down to
build a dataset (and beat the free tier's retention limit):

```bash
python eval/export_langsmith_traces.py        # uses LANGSMITH_* from .env
```

Writes to `eval/langsmith_export/` (gitignored): `traces_full.json` (everything
grouped by trace), `conversations.csv` (input → output), and `tool_calls.csv`
(every tool call + args + result + latency). This corpus is the natural input for
a future LLM-as-judge over real usage.

Knowing this trade-off (hosted vs. local) is itself a signal of maturity:
LangSmith for least friction, Phoenix/Langfuse when you can't send data out.

---

## Project structure

```
trip-planner-agent/
├─ src/trip_agent/
│  ├─ config.py     # env, provider, models, safety knobs, SYSTEM_PROMPT
│  ├─ tools.py      # the 4 @tool functions + HTTP helper + cache + HITL gate
│  ├─ llm.py        # build_llm(): provider-agnostic (groq/gemini/stub)
│  ├─ state.py      # State TypedDict (messages + add_messages reducer)
│  ├─ graph.py      # build_graph(): nodes, ToolNode, tools_condition, MemorySaver
│  └─ stub_llm.py   # deterministic fake chat model for offline demo/tests
├─ run.py           # CLI: --query/--provider/--stub/--thread + multi-turn REPL
├─ streamlit_app.py # optional web chat UI over the same graph
├─ eval/            # evaluation harness
│  ├─ eval_set.json #   the dataset (queries + expected behaviour)
│  ├─ evaluate.py   #   scores real output; prints a metric table -> JSON
│  └─ results/      #   saved runs (gitignored)
├─ tests/           # offline test suite (+ conftest with HTTP fakes)
├─ outputs/         # saved itineraries (gitignored)
├─ requirements.txt # pinned versions
├─ pyproject.toml   # makes src/ importable for tests
├─ .env.example
├─ README.md / ARCHITECTURE.md / TESTING.md
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design deep-dive and
[TESTING.md](TESTING.md) for an end-to-end manual test & demo walkthrough.

---

## Responsible AI

- **Grounding.** The system prompt forbids inventing numbers; every factual claim
  must come from a tool call. The model quotes tool output rather than guessing.
- **Human-in-the-loop.** The only action that changes the world
  (`save_itinerary`) cannot run silently — a human must approve the exact text
  before it's written. The gate is the choke point the LLM cannot bypass.
- **No runaway cost.** A hard iteration cap bounds the agent↔tools loop; HTTP
  calls time out and fail to a clean message rather than hanging.
- **Honest failure.** Tools surface real errors to the model instead of
  pretending they succeeded.
- **Speaks the user's language.** The system prompt makes the agent reply in
  whatever language the user wrote in (Arabic → Arabic, English → English).

---

## Data sources & attribution

This project is built entirely on free, keyless public APIs. Per their terms,
they are credited here (and in the app UI):

- **Weather & climate** by [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- **Exchange rates** by [ExchangeRate-API](https://www.exchangerate-api.com/) (open.er-api.com)
- **Public holidays** by [Nager.Date](https://date.nager.at/)
- **Destination guides** from [Wikivoyage](https://en.wikivoyage.org/) / [Wikipedia](https://en.wikipedia.org/) (CC BY-SA)
- **Country facts** from the [mledoze/countries](https://github.com/mledoze/countries) dataset (ODbL)

---

## Phase 2 Roadmap

Clean seams are already in place (search the code for `# PHASE 2:`).

1. **MCP migration.** Move the tools into a standalone **MCP server**
   (FastMCP) and consume them via `langchain-mcp-adapters`
   (`MultiServerMCPClient`). **The agent code doesn't change** — only the tool
   *source* — because the tools are already a clean, decoupled layer. Payoff: the
   same tools become reusable by *any* MCP client (Claude Desktop, Cursor, …),
   not just this agent.
2. **Graph-level human-in-the-loop.** Replace the CLI `y/N` with
   `interrupt_before=["tools"]` + the existing `MemorySaver` checkpointer, so
   approval is a first-class graph pause/resume instead of CLI logic.
3. **Even more tools** — timezones, flight/route hints, packing suggestions — to
   show the agent scales without changing the loop. *(Public holidays, travel
   guides, and month-based climate normals are already implemented.)*
4. **Serving** — a FastAPI endpoint + Dockerfile, and tracing via LangSmith.

*(Structured tool outputs — a typed `_*_core` dict rendered into the LLM-facing
string — are already implemented in `tools.py`.)*

---

## License

No license is included yet, so default copyright applies (all rights reserved).
If you'd like others to reuse it, add a license (e.g. MIT) later.
