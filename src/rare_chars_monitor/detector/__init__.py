"""Streaming rare-character and UTF-8 corruption detection core."""

from .core import DEFAULT_GB_THRESHOLD, GB_GATE, WIN, GBScorer, format_gb_reason
from .stream import RareDetector, Result, State
from .tool_spans import ToolSpanMatcher, ToolSpanState, detect_span_markers

__all__ = [
    "DEFAULT_GB_THRESHOLD",
    "GB_GATE",
    "GBScorer",
    "RareDetector",
    "Result",
    "State",
    "ToolSpanMatcher",
    "ToolSpanState",
    "WIN",
    "detect_span_markers",
    "format_gb_reason",
]
