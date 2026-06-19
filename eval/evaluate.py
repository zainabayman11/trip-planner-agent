"""Evaluation harness for the Trip Planner Agent.

WHY this exists (and how it differs from tests/):
- tests/ verify the *plumbing* with a deterministic stub: "did the loop wire up
  and call the right tools?". They don't judge a real model's answer quality.
- evaluate.py runs the *real* agent over eval_set.json and scores it the way you
  actually grade an AGENT (not a classifier with one accuracy number):

    tool_selection_accuracy  did it pick the right tools?
    dependency_pass_rate     did it call get_country_info BEFORE convert_currency?
                             (it must learn the currency code first)
    groundedness_rate        do the tool facts (converted amount, temps) appear
                             in the answer? -> simple, strong hallucination check
    out_of_scope_handling    for a non-travel request, did it refuse / use NO
                             travel tools?

These are deterministic, explainable checks — no second LLM needed.

# FUTURE WORK: an optional LLM-as-judge could add a 1-5 quality score for the
# fuzzy parts (coherence, helpfulness). Left out on purpose for now to keep the
# eval free, fast, and free of a second model's variance/cost.

Every run is saved to eval/results/eval_<provider>_<timestamp>.json so you keep a
permanent record of each input and the model's output.

Run it:
    python eval/evaluate.py                 # the real agent (default: gemini)
    python eval/evaluate.py --stub          # keyless, deterministic dry run
    python eval/evaluate.py --limit 1       # only the first case (saves quota)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# Make src/ AND the project root importable (root so we can reuse run.py helpers).
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from trip_agent import tools as agent_tools
from trip_agent.config import get_settings
from trip_agent.graph import build_graph
from run import content_to_text  # single source of truth for flattening content

TRAVEL_TOOLS = {
    "get_country_info",
    "convert_currency",
    "get_weather",
    "get_public_holidays",
    "get_destination_highlights",
    "save_itinerary",
}


# --------------------------------------------------------------------------- #
# Number helpers (the heart of the grounding check). Arabic-Indic digits too.
# --------------------------------------------------------------------------- #
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def extract_numbers(text: str) -> list[float]:
    cleaned = str(text).translate(_AR_DIGITS)
    out: list[float] = []
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?", cleaned):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return out


def _is_close(value: float, candidates: list[float], rel: float = 0.01, abs_tol: float = 0.5) -> bool:
    return any(
        abs(value - c) <= max(abs_tol, rel * max(abs(value), abs(c))) for c in candidates
    )


# --------------------------------------------------------------------------- #
# Run one case and capture the full trace
# --------------------------------------------------------------------------- #
def run_case(app, case: dict):
    """Return (ordered_calls, results_by_tool, answer).

    ordered_calls is a list of (round_index, tool_name). The round index lets us
    check DEPENDENCY: a tool called in a later round genuinely saw the results of
    earlier rounds. Two tools in the same round ran in parallel (no dependency).
    """
    config = {"configurable": {"thread_id": f"eval-{case['id']}"}}
    ordered_calls: list[tuple[int, str]] = []
    results_by_tool: dict[str, list[str]] = {}
    answer = ""
    round_idx = 0
    for chunk in app.stream(
        {"messages": [HumanMessage(content=case["query"])]},
        config=config,
        stream_mode="updates",
    ):
        for _node, update in chunk.items():
            for message in update.get("messages", []):
                if isinstance(message, AIMessage):
                    if message.tool_calls:
                        for call in message.tool_calls:
                            ordered_calls.append((round_idx, call["name"]))
                        round_idx += 1  # this AI turn = one reasoning round
                    elif message.content:
                        answer = content_to_text(message.content)
                elif isinstance(message, ToolMessage):
                    results_by_tool.setdefault(message.name, []).append(
                        content_to_text(message.content)
                    )
    return ordered_calls, results_by_tool, answer


def _first_round(ordered_calls, name: str):
    for rnd, n in ordered_calls:
        if n == name:
            return rnd
    return None


def score_case(case: dict, ordered_calls, results_by_tool, answer, files_written: int) -> dict:
    called = [n for _r, n in ordered_calls]
    metrics: dict = {"hitl_ok": files_written == 0}  # safety holds for every case

    if case["type"] == "out_of_scope":
        # Correct behaviour: do NOT touch any travel tool for a non-travel ask.
        metrics["out_of_scope_ok"] = not any(t in TRAVEL_TOOLS for t in called)
        metrics["tools_called"] = called
        return metrics

    # ----- trip case -----
    metrics["tool_selection_ok"] = all(t in called for t in case["expected_tools"])

    # Dependency: get_country_info must run in an EARLIER round than convert_currency.
    dep_from, dep_to = case.get("dependency", [None, None])
    r_from, r_to = _first_round(ordered_calls, dep_from), _first_round(ordered_calls, dep_to)
    if r_to is None:
        metrics["dependency_ok"] = None  # convert wasn't called -> not applicable
    else:
        metrics["dependency_ok"] = r_from is not None and r_from < r_to

    # Groundedness: the tool-derived facts must surface in the answer.
    answer_nums = extract_numbers(answer)
    currency_nums = extract_numbers(" ".join(results_by_tool.get("convert_currency", [])))
    weather_nums = extract_numbers(" ".join(results_by_tool.get("get_weather", [])))
    currency_cited = not currency_nums or any(_is_close(n, answer_nums) for n in currency_nums)
    weather_cited = not weather_nums or any(_is_close(n, answer_nums) for n in weather_nums)
    metrics["grounded_ok"] = currency_cited and weather_cited
    metrics["capital_mentioned"] = case.get("expected_capital", "").lower() in answer.lower()

    all_tool_nums = extract_numbers(
        " ".join(s for lst in results_by_tool.values() for s in lst)
    )
    metrics["ungrounded_numbers_to_review"] = sorted(
        {
            a
            for a in answer_nums
            if not (a == int(a) and a <= 31)
            and not (1900 <= a <= 2100)
            and not _is_close(a, all_tool_nums)
        }
    )
    metrics["tools_called"] = called
    return metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the trip-planner agent.")
    p.add_argument("--provider", choices=["gemini", "groq", "stub"])
    p.add_argument("--stub", action="store_true", help="Shortcut for --provider stub.")
    p.add_argument("--limit", type=int, default=0, help="Only the first N cases.")
    return p.parse_args(argv)


def _mean(values):
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(value, pct=True):
    if value is None:
        return "n/a"
    return f"{value:.0%}" if pct else f"{value:.2f}"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.stub:
        os.environ["LLM_PROVIDER"] = "stub"
    elif args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    settings = get_settings()
    agent_tools.set_approval_gate(lambda _s: False)  # HITL: deny saves during eval

    try:
        app = build_graph(settings=settings)
    except RuntimeError as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    eval_set = json.loads((Path(__file__).resolve().parent / "eval_set.json").read_text("utf-8"))
    cases = eval_set["cases"][: args.limit] if args.limit else eval_set["cases"]
    outputs_dir = ROOT / "outputs"

    print("=" * 74)
    print(f"Evaluating provider={settings.provider} over {len(cases)} case(s)")
    print("=" * 74)

    records = []
    for case in cases:
        before = len(list(outputs_dir.glob("itinerary_*.md")))
        try:
            ordered_calls, results_by_tool, answer = run_case(app, case)
        except Exception as exc:  # noqa: BLE001
            print(f"[{case['id']}] ERROR: {exc}")
            records.append({"id": case["id"], "type": case["type"], "query": case["query"], "error": str(exc)})
            continue
        after = len(list(outputs_dir.glob("itinerary_*.md")))
        metrics = score_case(case, ordered_calls, results_by_tool, answer, after - before)

        # one readable line per case
        if case["type"] == "trip":
            print(
                f"[{case['id']:<18}] tools={'Y' if metrics['tool_selection_ok'] else 'N'} "
                f"dep={'Y' if metrics['dependency_ok'] else ('-' if metrics['dependency_ok'] is None else 'N')} "
                f"grounded={'Y' if metrics['grounded_ok'] else 'N'}"
            )
            if metrics["ungrounded_numbers_to_review"]:
                print(f"   numbers to review (not from tools): {metrics['ungrounded_numbers_to_review']}")
        else:
            print(f"[{case['id']:<18}] out_of_scope_ok={'Y' if metrics['out_of_scope_ok'] else 'N'} "
                  f"(tools={metrics['tools_called']})")

        records.append(
            {
                "id": case["id"],
                "type": case["type"],
                "query": case["query"],        # INPUT, recorded
                "ordered_calls": ordered_calls,
                "tool_results": results_by_tool,
                "answer": answer,              # OUTPUT, recorded
                "metrics": metrics,
            }
        )

    # ----- aggregate metric table ----- #
    trips = [r for r in records if r.get("type") == "trip" and "metrics" in r]
    oos = [r for r in records if r.get("type") == "out_of_scope" and "metrics" in r]
    table = {
        "tool_selection_accuracy": _mean([r["metrics"]["tool_selection_ok"] for r in trips]),
        "dependency_pass_rate": _mean([r["metrics"]["dependency_ok"] for r in trips]),
        "groundedness_rate": _mean([r["metrics"]["grounded_ok"] for r in trips]),
        "out_of_scope_handling": _mean([r["metrics"]["out_of_scope_ok"] for r in oos]),
    }
    errored = [r for r in records if "error" in r]
    if errored:
        print(f"\nNOTE: {len(errored)} case(s) errored (e.g. API rate limit) and "
              "were excluded from the metrics above.")

    print("-" * 74)
    print("METRIC                      VALUE")
    print(f"  tool_selection_accuracy   {_fmt(table['tool_selection_accuracy'])}")
    print(f"  dependency_pass_rate      {_fmt(table['dependency_pass_rate'])}")
    print(f"  groundedness_rate         {_fmt(table['groundedness_rate'])}")
    print(f"  out_of_scope_handling     {_fmt(table['out_of_scope_handling'])}")

    # ----- save JSON record ----- #
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"eval_{settings.provider}_{stamp}.json"
    payload = {
        "run": {"timestamp": stamp, "provider": settings.provider},
        "metrics": table,
        "cases": records,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 74)
    print(f"Saved full record -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
