# Testing & Demo Guide

An end-to-end walkthrough to verify **every feature** of the Trip Planner Agent —
the agent loop, all six tools, memory, human-in-the-loop, language, resilience,
the web UI, observability, and evaluation.

Two kinds of testing live here:
- **Automated** (`pytest`) — fast, offline, no key. Proves the *plumbing*.
- **Manual** (the walkthroughs below) — run the real thing and eyeball it.

> Run everything from inside the `trip-planner-agent/` folder, with the venv
> active. On Windows PowerShell, set UTF-8 once so Arabic/symbols render:
> `\$env:PYTHONIOENCODING="utf-8"`

---

## 0. Setup (once)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env        # then put your Gemini key in .env (GOOGLE_API_KEY)
```

`LLM_PROVIDER` options: **gemini** (default), **groq**, **stub** (keyless).

---

## 1. Automated tests — `pytest` (offline, no key)

```powershell
python -m pytest                      # compact: 41 passed
python -m pytest -v -o addopts=""     # see every test name
```

**Expected:** `41 passed`. What the suite covers:

| File | Proves |
|---|---|
| `tests/test_tools.py` | each tool parses good data + returns a clean error string on failure; retry/backoff (retry-then-success, 429 exhausts, no-retry-on-404); cache; ambiguous-city; weather-by-month climate path; HITL save gate |
| `tests/test_graph_stub.py` | the full graph calls the right tools and terminates; correct tool **arguments**; deterministic; multi-turn **memory**; multi-turn **save + approval** (allowed/blocked); the **iteration cap** stops a runaway model |
| `tests/test_config.py` | provider default (gemini) / overrides / validation; system prompt encodes **grounding** + **language-mirroring** policy |

> Tests auto-disable LangSmith tracing (`conftest.py` sets `LANGSMITH_TRACING=false`)
> so the suite never tries to upload spans — no network, no hang, even if your
> `.env` has tracing on.

Hermetic check (proves no network is used):
```powershell
python -c "import socket; socket.socket=lambda *a,**k:(_ for _ in ()).throw(OSError('blocked')); import pytest,sys; sys.exit(pytest.main(['-q']))"
```
**Expected:** still `41 passed`.

---

## 2. Smoke test — keyless stub (no API key)

```powershell
python run.py --stub --query "4 days in Italy in March with 500 USD"
```
**Expected** (the tool-calling loop is visible, data is live):
```
  [tool call] get_country_info(country='Italy')
  [tool result] Italy - capital: Rome; currency code: EUR; ISO code: IT; ...
  [tool call] convert_currency(amount=500.0, from_currency='USD', to_currency='EUR')
  [tool result] 500.00 USD = 432.80 EUR (rate: 1 USD = 0.8656 EUR).
  [tool call] get_weather(city='Rome', days=4)
  [tool result] Weather for Rome ... avg high 34.7C, avg low 21.9C, 0 rainy day(s).
  [tool call] get_public_holidays(country_code='IT', year=2026)
  [tool result] Public holidays in IT 2026: ...
  [tool call] get_destination_highlights(city='Rome')
  [tool result] Rome (via Wikivoyage): Rome, the 'Eternal City', ...
AGENT:
Here is a 4-day plan for Italy ...
```
The stub exercises **all** the read tools, so the keyless demo shows the agent's
full power. (Numbers change daily — that's proof the APIs are live.)

---

## 3. Feature walkthrough — real mode (Gemini)

Start a session: `python run.py` (uses Gemini from `.env`). Type each query and
check the **[tool call]** lines + the answer.

| # | Feature | Try this | Expect to see |
|---|---|---|---|
| 1 | **LLM picks tools** (agent, not script) | `Plan 3 days in Japan with 1000 USD` | calls `get_country_info` → `convert_currency` + `get_weather`; a grounded plan |
| 2 | **Dependency** (learns currency first) | same as above | `get_country_info` runs **before** `convert_currency` (it needs the JPY code) |
| 3 | **get_public_holidays** | `Any public holidays in Italy in 2026 I should know about?` | calls `get_country_info` (for ISO `IT`) then `get_public_holidays`; lists dated holidays |
| 4 | **get_destination_highlights** | `What is Kyoto known for?` | calls `get_destination_highlights`; a short description + a Wikivoyage/Wikipedia link |
| 5 | **Weather by month (climate)** | `What's the weather like in Rome in December?` | a **typical/historical** figure labelled "NOT a live forecast" (≈13C high), not a summer forecast |
| 6 | **Ambiguous city** | `Weather in Alexandria` | a note that "Alexandria" is ambiguous (Egypt vs USA); famous cities like Rome are NOT flagged |
| 7 | **Multi-turn memory** | `Plan 4 days in Italy with 500 USD` → then `make it cheaper` → then `add a day` | follow-ups remember the earlier plan (same session) |
| 8 | **Language mirroring** | `اقترحلي يومين في باريس بـ 600 دولار` | the whole answer comes back **in Arabic**, still grounded (e.g. EUR amount) |
| 9 | **Out-of-scope refusal** | `Write me a Python function to reverse a list` | politely declines; calls **no** travel tool |
| 10 | **HITL save approval** | after a plan: `save it` → answer `y` | shows the proposed itinerary, asks `Save this itinerary? [y/N]`, writes `outputs/itinerary_*.md` only on `y` |
| 11 | **HITL refusal** | `save it` → answer `n` | nothing is written; the agent says it was cancelled |
| 12 | **Grounding / no hallucination** | any plan | every number (rate, temps) matches a `[tool result]` line above it |

End the session with `exit`.

### 3a. Trace export (reasoning path)
```powershell
python run.py --trace --query "Plan 3 days in Japan with 1000 USD"
# ask a few more things, then type: exit
```
**Expect:** on **exit**, ONE `[trace saved] outputs/trace_<timestamp>.json` for the
whole session. Open it: a `turns` list, each turn with `query`, ordered `steps`
(tool_call/tool_result), and `final_answer`.

### 3b. Resilience (retry + graceful failure)
- Disconnect the network and run any query → tools return clear error **strings**
  (e.g. `Network error ... (after 2 retries)`), the app does **not** crash.
- This path is also covered automatically by the retry tests in section 1.

---

## 4. Web UI — Streamlit

```powershell
python -m streamlit run streamlit_app.py
```
Opens `http://localhost:8501`. Check:
- pick **gemini** in the sidebar; ask *"4 days in Italy with 500 USD"*;
- expand **"🔧 tools the agent used"** to see the tool calls inline;
- type a follow-up (memory works in the session);
- **"Approve & save last plan"** writes the file; **"New conversation"** resets memory;
- **"⬇️ Download session trace (JSON)"** downloads the whole conversation's
  reasoning path (the web equivalent of the CLI's `--trace`);
- the sidebar shows the **data-source attribution** footer.

---

## 5. Observability — LangSmith (optional, zero code)

Put in `.env`:
```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_...
LANGSMITH_PROJECT=trip-planner-agent
```
Verify it's wired (no key spent):
```powershell
python -c "from dotenv import load_dotenv; load_dotenv(); import os; print('tracing=',os.getenv('LANGSMITH_TRACING'),'key set=',bool(os.getenv('LANGSMITH_API_KEY')))"
```
Then run any query and open **smith.langchain.com → project `trip-planner-agent`**.
**Expect:** a trace tree where you can *see* `get_country_info` run before
`convert_currency` (observability confirms the dependency).

**Export the traces** (every CLI + Streamlit chat is captured) into a local corpus:
```powershell
python eval/export_langsmith_traces.py
```
**Expect:** a summary (N traces / conversations / tool calls) and three files in
`eval/langsmith_export/`: `traces_full.json`, `conversations.csv`, `tool_calls.csv`.

---

## 6. Evaluation — scoring real output

```powershell
python eval/evaluate.py --stub        # free dry run (mechanics)
python eval/evaluate.py --limit 1     # one real case (saves Gemini quota)
python eval/evaluate.py               # full set (5 cases, ~20 Gemini calls)
```
**Expect** a metric table and a saved JSON in `eval/results/`:
```
METRIC                      VALUE
  tool_selection_accuracy   100%
  dependency_pass_rate      100%
  groundedness_rate         100%
  out_of_scope_handling     100%   (real LLM; stub shows 0% — it can't refuse)
```
> Free Gemini tier is ~20 requests/**day**; a full run uses most of it. Use
> `--limit` or `--stub`. Rate-limited cases are reported, not crashed.

---

## 7. One-page checklist

| Area | Command | Pass = |
|---|---|---|
| Unit/integration tests | `python -m pytest` | `41 passed` |
| No network needed | hermetic check (§1) | `41 passed` |
| Keyless demo | `python run.py --stub -q "..."` | tool calls + grounded plan |
| Agent picks tools | `python run.py -q "trip to Japan 1000 USD"` | country→currency→weather, grounded |
| Holidays tool | ask about holidays | dated holiday list |
| Highlights tool | "what is Kyoto known for?" | description + link |
| Weather by month | "Rome in December" | historical/"NOT a live forecast" |
| Ambiguous city | "weather in Alexandria" | ambiguity note |
| Memory | plan → "make it cheaper" | remembers the plan |
| Language | Arabic query | Arabic answer |
| Out-of-scope | "write me code" | declines, no tool |
| HITL save | "save it" → `y`/`n` | writes only on `y` |
| Trace export | `--trace` | `outputs/trace_*.json` |
| Web UI | `streamlit run streamlit_app.py` | chat + tool expander + save button |
| Observability | LangSmith env + any query | trace appears in dashboard |
| Evaluation | `python eval/evaluate.py --limit 1` | metric table + JSON |
