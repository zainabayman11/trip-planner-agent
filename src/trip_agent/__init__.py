"""Trip Planner Agent — a LangGraph tool-calling agent.

The LLM autonomously decides which external travel tools to call to answer a
trip question. This package is intentionally small and provider-agnostic; the
public building blocks are re-exported here for convenience.
"""

from __future__ import annotations

from .config import SYSTEM_PROMPT, Settings, get_settings
from .graph import build_graph
from .llm import build_llm
from .state import State
from .tools import TOOLS

__all__ = [
    "SYSTEM_PROMPT",
    "Settings",
    "get_settings",
    "build_graph",
    "build_llm",
    "State",
    "TOOLS",
]

__version__ = "1.0.0"
