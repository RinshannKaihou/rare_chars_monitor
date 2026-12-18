"""Environment-based configuration and validation for rare_chars_monitor."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any, Mapping, Optional

from .detector.core import DEFAULT_GB_THRESHOLD
from .vocab.tables import DEFAULT_MODEL_PATH, load_rare_model

MODES = ("off", "intercept")
TOOL_CALL_MODES = ("exclude", "off")
DEFAULT_STOP_PREFIX = "rare_chars_monitor: "


@dataclass(frozen=True)
class MonitorConfig:
    """Validated runtime settings for MonitorService and the vLLM plugin."""

    mode: str = "off"
    tool_call: str = "exclude"
    think_end: Any = "auto"                  # "auto" | None | int
    model: str = DEFAULT_MODEL_PATH          # path to rare_chars_model.npz
    gb_threshold: float = DEFAULT_GB_THRESHOLD
    tokenizer: Optional[str] = None          # optional explicit tokenizer / model dir / .npz override
    stop_prefix: str = DEFAULT_STOP_PREFIX

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def tool_spans_arg(self) -> Any:
        return "auto" if self.tool_call == "exclude" else None


def _parse_think_end(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if not val or low == "auto":
        return "auto"
    if low == "none":
        return None
    try:
        tid = int(val)
    except ValueError as exc:
        raise ValueError(f"RARE_MONITOR_THINK_END={raw!r}: expected 'auto', 'none', or a non-negative integer") from exc
    if tid < 0:
        raise ValueError(f"RARE_MONITOR_THINK_END={raw!r}: token id must be >= 0")
    return tid


def _parse_gb_threshold(raw: str) -> float:
    val = raw.strip()
    if not val:
        return DEFAULT_GB_THRESHOLD
    try:
        thr = float(val)
    except ValueError as exc:
        raise ValueError(f"RARE_MONITOR_GB_THRESHOLD={raw!r}: expected a finite float") from exc
    if not math.isfinite(thr):
        raise ValueError(f"RARE_MONITOR_GB_THRESHOLD={raw!r}: expected a finite float")
    return thr


def load_env_config(env: Optional[Mapping[str, str]] = None) -> MonitorConfig:
    """Parse and validate RARE_MONITOR_* environment variables."""
    src = os.environ if env is None else env
    mode = (src.get("RARE_MONITOR_MODE", "off") or "off").strip().lower()
    if mode not in MODES:
        raise ValueError(f"RARE_MONITOR_MODE={mode!r}: expected one of {MODES}")
    if mode == "off":
        return MonitorConfig(mode="off")

    tool_call = (src.get("RARE_MONITOR_TOOL_CALL", "exclude") or "exclude").strip().lower()
    if tool_call not in TOOL_CALL_MODES:
        raise ValueError(f"RARE_MONITOR_TOOL_CALL={tool_call!r}: expected one of {TOOL_CALL_MODES}")

    think_end = _parse_think_end(src.get("RARE_MONITOR_THINK_END", "auto") or "auto")
    gb_threshold = _parse_gb_threshold(src.get("RARE_MONITOR_GB_THRESHOLD", "") or "")

    raw_model = (src.get("RARE_MONITOR_MODEL", "") or "").strip()
    model_path = DEFAULT_MODEL_PATH if not raw_model or raw_model in ("default", "rc2t") else os.path.expanduser(raw_model)
    load_rare_model(model_path)

    raw_tok = (src.get("RARE_MONITOR_TOKENIZER", "") or "").strip()
    tokenizer = os.path.expanduser(raw_tok) if raw_tok else None
    stop_prefix = src.get("RARE_MONITOR_STOP_PREFIX") or DEFAULT_STOP_PREFIX
    return MonitorConfig(
        mode=mode,
        tool_call=tool_call,
        think_end=think_end,
        model=model_path,
        gb_threshold=gb_threshold,
        tokenizer=tokenizer,
        stop_prefix=stop_prefix,
    )
