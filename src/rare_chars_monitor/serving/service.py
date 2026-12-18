"""Synchronous fail-open per-OutputProcessor streaming rare_chars monitor service."""

from __future__ import annotations

from collections import Counter
import logging
from typing import Any, Dict, Optional, Sequence

from ..config import MonitorConfig
from ..detector.stream import RareDetector, State
from ..vocab.tables import VocabBundle

log = logging.getLogger("rare_chars_monitor")


class MonitorService:
    """Per-request streaming rare_chars monitor for one vLLM OutputProcessor.

    Evaluates tokens synchronously on every step (`bad_utf8` with 0-token delay;
    `gb>3.85 & letter` with 1-token look-ahead) using an allocation-free 1-token fast path.
    """

    def __init__(self, cfg: MonitorConfig, tokenizer_target: Any) -> None:
        self.cfg = cfg
        self.det = RareDetector(
            tokenizer_target,
            model=cfg.model,
            gb_threshold=cfg.gb_threshold,
            think_end=cfg.think_end,
            tool_spans=cfg.tool_spans_arg,
        )
        self.bundle: VocabBundle = self.det.bundle
        self.think_end = self.det.think_end
        self.tool_spans = self.det.tool_spans
        self.states: Dict[str, State] = {}
        self.tokens: Dict[str, int] = {}
        self.counters: Counter[str] = Counter()
        log.info(
            "[rare_chars_monitor] initialized: mode=%s vocab_size=%d think_end=%s tool_spans=%d gb_threshold=%s",
            cfg.mode,
            self.bundle.vocab_size,
            self.think_end,
            len(self.tool_spans),
            self.det.gb_threshold,
        )

    def _fail(self, rid: str, error: Exception, where: str) -> None:
        self.counters["errors"] += 1
        log.warning(
            "[rare_chars_monitor] fail-open error in %s for request %s: %s: %s",
            where,
            rid,
            type(error).__name__,
            error,
        )
        self.states.pop(rid, None)

    def register(self, rid: str) -> None:
        self.tokens[rid] = 0
        self.counters["requests"] += 1
        try:
            self.states[rid] = self.det.start()
        except Exception as exc:
            self._fail(rid, exc, "register")

    def feed(self, rid: str, token_ids: Sequence[int], *, can_intercept: bool = True) -> Optional[str]:
        if not token_ids:
            return None
        if rid in self.tokens:
            self.tokens[rid] += len(token_ids)
        st = self.states.get(rid)
        if st is None:
            return None
        try:
            res = self.det.feed(st, token_ids)
        except Exception as exc:
            self._fail(rid, exc, "feed")
            return None
        if res is None:
            return None

        self.states.pop(rid, None)
        self.counters["alerts"] += 1
        action = "intercept" if can_intercept else "already_finished"
        log.warning(
            "[rare_chars_monitor] %s rare_chars alert: request_id=%s fired_at=%d tokens_seen=%d reason=%s",
            action,
            rid,
            res.fired_at,
            self.tokens.get(rid, 0),
            res.reason,
        )
        if not can_intercept:
            return None
        self.counters["intercepts"] += 1
        return self.cfg.stop_prefix + res.reason

    def finish(self, rid: str, finish_reason: str) -> None:
        st = self.states.pop(rid, None)
        if st is not None:
            try:
                res = self.det.finish(st)
                if res.is_ill:
                    self.counters["alerts_after_end"] += 1
                    log.warning(
                        "[rare_chars_monitor] alert after_end: request_id=%s fired_at=%d finish_reason=%s reason=%s",
                        rid,
                        res.fired_at,
                        finish_reason,
                        res.reason,
                    )
            except Exception as exc:
                self._fail(rid, exc, "finish")
        self.counters["tokens"] += self.tokens.pop(rid, 0)
        self.counters["finished"] += 1

    def abort(self, rid: str) -> None:
        self.states.pop(rid, None)
        if self.tokens.pop(rid, None) is not None:
            self.counters["aborted"] += 1

    def close(self) -> None:
        self.states.clear()
        self.tokens.clear()
