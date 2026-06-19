# -*- coding: utf-8 -*-
"""Export ALL LangSmith traces for this project to local files.

WHY: every CLI (`run.py`) and Streamlit turn auto-traces to LangSmith (because
LANGSMITH_TRACING=true). This script pulls those traces down so you build a
local corpus of REAL conversations — input, output, every tool call + result —
that you can later run an LLM-as-judge over (and the free tier has limited
retention, so exporting keeps them).

What you get (in eval/langsmith_export/):
  traces_full.json   -> everything, grouped by trace (one agent run = one trace)
  conversations.csv  -> human input -> ai output (the root runs)
  tool_calls.csv     -> every tool call: name, args, result, error, latency

Run (from the project root, with the venv active):
  python eval/export_langsmith_traces.py
  python eval/export_langsmith_traces.py --project my-project --days 14
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

# Project root (this script lives in eval/). Load the SAME .env the agent uses,
# so LANGSMITH_API_KEY / LANGSMITH_PROJECT are picked up with zero extra setup.
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Same TLS fix as the agent: corporate AV/proxies (e.g. Avast) intercept HTTPS
# and break certifi, which would make the LangSmith API call fail. truststore
# trusts the OS certificate store instead. No-op if truststore isn't installed.
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:  # pragma: no cover - environment-specific best effort
    pass

from langsmith import Client  # noqa: E402 - imported after the TLS tweak above

OUT_DIR = ROOT / "eval" / "langsmith_export"


def run_to_dict(r) -> dict:
    """Flatten one LangSmith run into a plain, JSON-serialisable dict."""
    latency = None
    if r.start_time and r.end_time:
        latency = round((r.end_time - r.start_time).total_seconds(), 3)
    return {
        "id": str(r.id),
        "trace_id": str(r.trace_id),
        "parent_run_id": str(r.parent_run_id) if r.parent_run_id else None,
        "name": r.name,
        "run_type": r.run_type,  # "chain" / "llm" / "tool"
        "inputs": r.inputs,  # for tools: the args
        "outputs": r.outputs,  # for tools: the result
        "error": r.error,  # None unless it raised
        "start_time": r.start_time.isoformat() if r.start_time else None,
        "latency_s": latency,
        "total_tokens": getattr(r, "total_tokens", None),
        "tags": list(r.tags or []),
        "metadata": (r.extra or {}).get("metadata", {}),
    }


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export LangSmith traces to local files.")
    p.add_argument(
        "--project",
        default=os.getenv("LANGSMITH_PROJECT", "trip-planner-agent"),
        help="LangSmith project name (defaults to LANGSMITH_PROJECT or trip-planner-agent).",
    )
    p.add_argument(
        "--days",
        type=int,
        default=0,
        help="Only export runs from the last N days (0 = all available).",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if not os.getenv("LANGSMITH_API_KEY"):
        print(
            "LANGSMITH_API_KEY is not set. Add it to .env (and LANGSMITH_TRACING=true), "
            "run the agent a few times to create traces, then re-run this export.",
            file=sys.stderr,
        )
        return 1

    # Fail fast instead of hanging: a short timeout + a single retry, so a
    # blocked network (e.g. a TLS-intercepting proxy) errors quickly.
    try:
        from urllib3.util import Retry

        retry = Retry(total=1, backoff_factor=0.3)
    except Exception:  # pragma: no cover
        retry = None
    client = Client(timeout_ms=15000, retry_config=retry)  # key read from env

    kwargs = {"project_name": args.project}
    if args.days > 0:
        # utcnow() is fine on 3.11; we only need a naive UTC cutoff.
        kwargs["start_time"] = datetime.utcnow() - timedelta(days=args.days)

    print(f"Pulling runs from project '{args.project}' ...")
    try:
        # Pull ALL runs (root + llm + tool) so we capture tool calls & actions too.
        all_runs = list(client.list_runs(**kwargs))
    except Exception as exc:  # noqa: BLE001 - surface a clear message, no stack trace
        print(f"Could not list runs: {exc}", file=sys.stderr)
        msg = str(exc)
        if "429" in msg or "Rate limit" in msg:
            print(
                "\nLangSmith free-tier rate limit. Wait a minute and re-run "
                "(or pass --days to fetch a smaller window).",
                file=sys.stderr,
            )
        elif "CERTIFICATE_VERIFY_FAILED" in msg or "SSLError" in msg:
            print(
                "\nThis looks like TLS interception (e.g. Avast / a corporate "
                "proxy) blocking api.smith.langchain.com. Your local `--trace` "
                "files in outputs/ already capture the SAME conversations "
                "(input, output, tool calls) OFFLINE — use those as the corpus.",
                file=sys.stderr,
            )
        else:
            print(
                "Check the project name (--project) and that this key can read it.",
                file=sys.stderr,
            )
        return 1

    print(f"  pulled {len(all_runs)} runs")
    if not all_runs:
        print(
            "No runs found. Make sure tracing is on and you've chatted with the "
            "agent (CLI or Streamlit) under this project name."
        )
        return 0

    records = [run_to_dict(r) for r in all_runs]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Group everything by trace (one conversation/agent run = one trace).
    by_trace: dict[str, list] = defaultdict(list)
    for rec in records:
        by_trace[rec["trace_id"]].append(rec)
    traces = []
    for tid, runs in by_trace.items():
        runs.sort(key=lambda x: x["start_time"] or "")
        traces.append({"trace_id": tid, "n_steps": len(runs), "runs": runs})

    (OUT_DIR / "traces_full.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    # 2) Conversations = root runs (no parent): human input -> ai output.
    roots = [r for r in records if r["parent_run_id"] is None]
    with open(OUT_DIR / "conversations.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["trace_id", "name", "input", "output", "error", "latency_s", "start_time"])
        for r in roots:
            w.writerow([
                r["trace_id"], r["name"],
                json.dumps(r["inputs"], ensure_ascii=False, default=str),
                json.dumps(r["outputs"], ensure_ascii=False, default=str),
                r["error"], r["latency_s"], r["start_time"],
            ])

    # 3) Tool calls = every run of type "tool": name, args, result, error.
    tool_runs = [r for r in records if r["run_type"] == "tool"]
    with open(OUT_DIR / "tool_calls.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["trace_id", "tool_name", "args", "result", "error", "latency_s", "start_time"])
        for r in tool_runs:
            w.writerow([
                r["trace_id"], r["name"],
                json.dumps(r["inputs"], ensure_ascii=False, default=str),
                json.dumps(r["outputs"], ensure_ascii=False, default=str),
                r["error"], r["latency_s"], r["start_time"],
            ])

    n_errors = sum(1 for r in records if r["error"])
    print(f"\nSaved to {OUT_DIR}")
    print(f"  traces_full.json   : {len(traces)} traces")
    print(f"  conversations.csv  : {len(roots)} conversations")
    print(f"  tool_calls.csv     : {len(tool_runs)} tool calls")
    print(f"  runs with errors   : {n_errors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
