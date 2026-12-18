"""Streaming tool-call span exclusion with explicit <think>...</think> protection."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MarkerSeq = Tuple[int, ...]
ToolSpan = Tuple[MarkerSeq, Optional[MarkerSeq]]
ThinkPair = Tuple[MarkerSeq, MarkerSeq]

SINGLE_TOOL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
    ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"),
    ("<|tool_call_begin|>", "<|tool_call_end|>"),
    ("<|tool_call|>", "<|/tool_call|>"),
    ("<|call|>", "<|/call|>"),
    ("<function_call>", "</function_call>"),
    ("<|plugin|>", "<|/plugin|>"),
    ("<|action_start|>", "<|action_end|>"),
)
OPEN_TOOL_MARKERS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("[TOOL_CALLS]", ("[/TOOL_CALLS]",)),
    ("<|python_tag|>", ("<|eom_id|>",)),
)
SINGLE_THINK_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|thought_start|>", "<|thought_end|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("[THINK]", "[/THINK]"),
    ("<thought>", "</thought>"),
)

_DSML_TAGS = ("function_calls", "tool_calls", " calls")
_DSML_PARTS = ("function_calls", "tool_calls", " calls", "\u0120calls", "\u2581calls")
_DSML_SUBS = frozenset(s[i:j] for s in _DSML_PARTS for i in range(len(s)) for j in range(i + 1, len(s) + 1))
_ALL_CANDIDATES: Tuple[str, ...] = (
    *(t for pair in SINGLE_TOOL_PAIRS for t in pair),
    *(s for s, _ in OPEN_TOOL_MARKERS),
    *(e for _, ends in OPEN_TOOL_MARKERS for e in ends),
    *(t for pair in SINGLE_THINK_PAIRS for t in pair),
    "<|open|>", "<|close|>", "<|sep|>", "tools", "think", "｜DSML｜", "<dsml:", "</dsml:",
)
SPAN_RELEVANT_PIECES = frozenset(_ALL_CANDIDATES) | _DSML_SUBS


def _build_dsml_merge_ranks(merges: Sequence[Any]) -> Dict[Tuple[str, str], int]:
    ranks: Dict[Tuple[str, str], int] = {}
    for rank, item in enumerate(merges):
        parts = item.split(" ") if isinstance(item, str) else item
        if isinstance(parts, (list, tuple)) and len(parts) == 2 and all(isinstance(x, str) for x in parts):
            if (parts[0] + parts[1]) in _DSML_SUBS:
                ranks[(parts[0], parts[1])] = rank
    return ranks


def _bpe_encode_ascii(
    text: str,
    piece_to_id: Dict[str, int],
    merge_ranks: Dict[Tuple[str, str], int],
    space_char: Optional[str] = None,
) -> Optional[MarkerSeq]:
    if " " in text:
        rep = space_char or ("\u0120" if "\u0120" in piece_to_id else ("\u2581" if "\u2581" in piece_to_id else " "))
        text = text.replace(" ", rep)
    syms = list(text)
    if any(ch not in piece_to_id for ch in syms):
        return None
    while len(syms) > 1:
        best = min(((merge_ranks[p], p) for p in zip(syms, syms[1:]) if p in merge_ranks), default=None)
        if best is None:
            break
        pa, pb = best[1]
        merged: List[str] = []
        i = 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == pa and syms[i + 1] == pb:
                merged.append(pa + pb)
                i += 2
            else:
                merged.append(syms[i])
                i += 1
        syms = merged
    return tuple(int(piece_to_id[s]) for s in syms) if all(s in piece_to_id for s in syms) else None


def detect_span_markers(
    piece_to_id: Dict[str, int],
    chunks: Optional[Sequence[bytes]] = None,
    merges: Optional[Sequence[Any]] = None,
    encode_fn: Optional[Callable[[str], Any]] = None,
    space_char: Optional[str] = None,
) -> Tuple[Tuple[ToolSpan, ...], Tuple[ThinkPair, ...]]:
    """Single-pass auto-detection of both tool-call spans and explicit think marker pairs."""
    bytes_to_id: Dict[bytes, int] = {}
    if chunks is not None:
        needed = {s.encode("utf-8") for s in _ALL_CANDIDATES if s not in piece_to_id}
        if needed:
            for i, b in enumerate(chunks):
                if b in needed and b not in bytes_to_id:
                    bytes_to_id[b] = i
                    if len(bytes_to_id) == len(needed):
                        break

    def lookup(text: str) -> Optional[int]:
        tid = piece_to_id.get(text)
        return int(tid) if tid is not None else bytes_to_id.get(text.encode("utf-8"))

    def enc_ids(text: str) -> Optional[MarkerSeq]:
        assert encode_fn is not None
        try:
            res = encode_fn(text)
        except Exception:
            return None
        ids = res.ids if hasattr(res, "ids") else res
        return tuple(int(x) for x in ids) if ids else None

    tools: Dict[MarkerSeq, Optional[MarkerSeq]] = {}
    thinks: Dict[MarkerSeq, MarkerSeq] = {}
    for s_tok, e_tok in SINGLE_TOOL_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            tools.setdefault((sid,), (eid,))
    for s_tok, end_cands in OPEN_TOOL_MARKERS:
        sid = lookup(s_tok)
        if sid is not None:
            eid = next((lookup(ec) for ec in end_cands if lookup(ec) is not None), None)
            tools.setdefault((sid,), (eid,) if eid is not None else None)
    for s_tok, e_tok in SINGLE_THINK_PAIRS:
        sid, eid = lookup(s_tok), lookup(e_tok)
        if sid is not None and eid is not None:
            thinks.setdefault((sid,), (eid,))

    id_open, id_close, id_sep = lookup("<|open|>"), lookup("<|close|>"), lookup("<|sep|>")
    if id_open is not None and id_close is not None and id_sep is not None:
        for word, dst in (("tools", tools), ("think", thinks)):
            wid = lookup(word)
            if wid is not None:
                dst.setdefault((id_open, wid, id_sep), (id_close, wid, id_sep))  # type: ignore[arg-type]

    dsml_specs: List[Tuple[str, int, str, int]] = []
    id_dsml = lookup("｜DSML｜")
    if id_dsml is not None:
        dsml_specs.append(("｜DSML｜", id_dsml, "｜DSML｜", id_dsml))
    id_d_open, id_d_close = lookup("<dsml:"), lookup("</dsml:")
    if id_d_open is not None and id_d_close is not None:
        dsml_specs.append(("<dsml:", id_d_open, "</dsml:", id_d_close))

    if dsml_specs:
        ranks: Optional[Dict[Tuple[str, str], int]] = None
        for tag in _DSML_TAGS:
            tail: Optional[MarkerSeq] = None
            tail_ready = False
            for sp, sid, ep, eid in dsml_specs:
                if encode_fn is not None:
                    s_seq = enc_ids(sp + tag)
                    e_seq = s_seq if sp == ep else enc_ids(ep + tag)
                    if s_seq and e_seq and len(s_seq) >= 2 and s_seq[0] == sid and e_seq[0] == eid:
                        tools.setdefault(s_seq, e_seq)
                        continue
                if merges is not None:
                    if not tail_ready:
                        ranks = _build_dsml_merge_ranks(merges) if ranks is None else ranks
                        tail = _bpe_encode_ascii(tag, piece_to_id, ranks, space_char=space_char)
                        tail_ready = True
                    if tail is not None:
                        tools.setdefault((sid,) + tail, (eid,) + tail)

    return tuple(tools.items()), tuple(thinks.items())


def _to_seq(seq: Any, label: str = "marker", vocab_size: Optional[int] = None) -> MarkerSeq:
    is_int = isinstance(seq, (int, np.integer)) and not isinstance(seq, (bool, np.bool_))
    raw = (seq,) if is_int else seq
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) == 0:
        raise ValueError(f"{label} must be a token id or non-empty sequence of token ids, got {seq!r}")
    out: List[int] = []
    for x in raw:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"{label} must contain integer token ids, got {x!r}")
        tid = int(x)
        if tid < 0 or (vocab_size is not None and tid >= vocab_size):
            raise ValueError(f"{label} token id {tid} out of range")
        out.append(tid)
    return tuple(out)


def resolve_tool_spans(
    detected_spans: Tuple[ToolSpan, ...],
    detected_thinks: Tuple[ThinkPair, ...],
    tool_spans: Any = "auto",
    think_pairs: Any = "auto",
    vocab_size: Optional[int] = None,
) -> Tuple[Tuple[ToolSpan, ...], Tuple[ThinkPair, ...]]:
    if tool_spans is None:
        return (), ()
    if isinstance(tool_spans, str) and tool_spans == "auto":
        spans = tuple(
            (_to_seq(s, "tool_spans start"), None if e is None else _to_seq(e, "tool_spans end"))
            for s, e in detected_spans
        )
        if vocab_size is not None:
            spans = tuple(
                (s, e)
                for s, e in spans
                if all(t < vocab_size for t in s) and (e is None or all(t < vocab_size for t in e))
            )
    else:
        if isinstance(tool_spans, (str, bytes)):
            raise ValueError(f"tool_spans must be 'auto', None, or a sequence of (start, end) pairs, got {tool_spans!r}")
        spans = tuple(
            (
                _to_seq(s, "tool_spans start", vocab_size),
                None if e is None else _to_seq(e, "tool_spans end", vocab_size),
            )
            for s, e in tool_spans
        )
    if not spans or think_pairs is None:
        return spans, ()
    if isinstance(think_pairs, str) and think_pairs == "auto":
        thinks = tuple((_to_seq(s, "think_pairs start"), _to_seq(e, "think_pairs end")) for s, e in detected_thinks)
        if vocab_size is not None:
            thinks = tuple(
                (s, e) for s, e in thinks if all(t < vocab_size for t in s) and all(t < vocab_size for t in e)
            )
    else:
        if isinstance(think_pairs, (str, bytes)):
            raise ValueError(f"think_pairs must be 'auto', None, or a sequence of (start, end) pairs, got {think_pairs!r}")
        thinks = tuple(
            (_to_seq(s, "think_pairs start", vocab_size), _to_seq(e, "think_pairs end", vocab_size))
            for s, e in think_pairs
        )
    return spans, thinks


def _advance_end(tail: List[int], tid: int, end: MarkerSeq) -> bool:
    tail.append(tid)
    while tail:
        t = tuple(tail)
        if t == end:
            tail.clear()
            return True
        if len(t) < len(end) and end[: len(t)] == t:
            return False
        tail.pop(0)
    return False


class ToolSpanState:
    __slots__ = (
        "raw_pos",
        "in_tool",
        "active_tool_end",
        "tool_tail",
        "in_think",
        "active_think_end",
        "think_tail",
        "buf",
        "buf_start",
    )

    def __init__(self) -> None:
        self.raw_pos, self.buf_start = 0, 0
        self.in_tool, self.in_think = False, False
        self.active_tool_end: Optional[MarkerSeq] = None
        self.active_think_end: Optional[MarkerSeq] = None
        self.tool_tail: List[int] = []
        self.think_tail: List[int] = []
        self.buf: List[int] = []


class ToolSpanMatcher:
    """Immutable, chunk-size-invariant streaming filter excluding tool-call spans."""

    def __init__(
        self,
        tool_spans: Sequence[ToolSpan],
        think_pairs: Sequence[ThinkPair] = (),
        vocab_size: Optional[int] = None,
    ) -> None:
        self.tool_spans = tuple((_to_seq(s), None if e is None else _to_seq(e)) for s, e in tool_spans)
        self.think_pairs = tuple((_to_seq(s), _to_seq(e)) for s, e in think_pairs)
        self._start_to_end = dict(self.tool_spans)
        self._start_prefixes = frozenset(s[:k] for s in self._start_to_end for k in range(1, len(s)))
        self._think_start_to_end = dict(self.think_pairs)
        self._think_start_prefixes = frozenset(s[:k] for s in self._think_start_to_end for k in range(1, len(s)))

        triggers = {s[0] for s in self._start_to_end} | {s[0] for s in self._think_start_to_end}
        self._outside_triggers = frozenset(triggers)
        self._outside_lut: Optional[np.ndarray] = None
        if vocab_size and vocab_size > 0 and triggers:
            lut = np.zeros(int(vocab_size), dtype=bool)
            for tid in triggers:
                if 0 <= tid < vocab_size:
                    lut[tid] = True
            self._outside_lut = lut

    @staticmethod
    def start() -> ToolSpanState:
        return ToolSpanState()

    def _has_outside_trigger(self, tok: np.ndarray) -> bool:
        if not self._outside_triggers:
            return False
        lut = self._outside_lut
        if lut is not None and int(tok.min()) >= 0 and int(tok.max()) < len(lut):
            return bool(lut[tok].any())
        return any(x in self._outside_triggers for x in tok.tolist())

    def _is_outside_trigger_one(self, tid: int) -> bool:
        if not self._outside_triggers:
            return False
        lut = self._outside_lut
        if lut is not None and 0 <= tid < len(lut):
            return bool(lut[tid])
        return tid in self._outside_triggers

    def _update_think(self, tst: ToolSpanState, tid: int) -> None:
        if not self._think_start_to_end:
            return
        if tst.in_think:
            assert tst.active_think_end is not None
            if _advance_end(tst.think_tail, tid, tst.active_think_end):
                tst.in_think, tst.active_think_end = False, None
            return
        tst.think_tail.append(tid)
        while tst.think_tail:
            t = tuple(tst.think_tail)
            end = self._think_start_to_end.get(t)
            if end is not None:
                tst.in_think, tst.active_think_end = True, end
                tst.think_tail.clear()
                return
            if t in self._think_start_prefixes:
                return
            tst.think_tail.pop(0)

    def try_fast_one(self, tst: ToolSpanState, tid: int) -> Optional[Tuple[int, int]]:
        """Allocation-free single-token fast path.

        Returns:
          - `(raw_pos, tid)` when the token passes directly through as data;
          - `(-1, 0)` when the token is silently skipped inside an active tool span;
          - `None` when the token requires full state-machine processing via `feed()`.
        """
        if not tst.in_tool and not tst.in_think and not tst.buf and not tst.think_tail:
            if not self._is_outside_trigger_one(tid):
                pos = tst.raw_pos
                tst.raw_pos = pos + 1
                return pos, tid
            return None
        if tst.in_tool:
            end = tst.active_tool_end
            if end is None or ((len(end) == 1 or not tst.tool_tail) and tid != end[0]):
                tst.raw_pos += 1
                return -1, 0
            return None
        if tst.in_think:
            end = tst.active_think_end
            assert end is not None
            if (len(end) == 1 or not tst.think_tail) and tid != end[0]:
                pos = tst.raw_pos
                tst.raw_pos = pos + 1
                return pos, tid
            return None
        return None

    def feed(self, tst: ToolSpanState, tokens: Sequence[int] | np.ndarray) -> List[Tuple[Any, ...]]:
        tok = np.asarray(tokens, dtype=np.int64)
        n = len(tok)
        if not n:
            return []

        if not tst.in_tool and not tst.in_think and not tst.buf and not tst.think_tail:
            if not self._has_outside_trigger(tok):
                start = tst.raw_pos
                tst.raw_pos += n
                return [("data", start, tok)]
        elif tst.in_tool:
            end = tst.active_tool_end
            if end is None or ((len(end) == 1 or not tst.tool_tail) and not bool((tok == end[0]).any())):
                tst.raw_pos += n
                return []
        elif tst.in_think:
            end = tst.active_think_end
            assert end is not None
            if (len(end) == 1 or not tst.think_tail) and not bool((tok == end[0]).any()):
                start = tst.raw_pos
                tst.raw_pos += n
                return [("data", start, tok)]

        events: List[Tuple[Any, ...]] = []
        out_start = 0
        out_tok: List[int] = []

        def flush_out() -> None:
            if out_tok:
                events.append(("data", out_start, np.asarray(out_tok, dtype=np.int64)))
                out_tok.clear()

        def emit_one(pos: int, tid: int) -> None:
            nonlocal out_start
            if not out_tok:
                out_start = pos
            out_tok.append(tid)
            self._update_think(tst, tid)

        start_to_end, start_prefixes, pos0 = self._start_to_end, self._start_prefixes, tst.raw_pos
        tok_list = tok.tolist()
        idx = 0
        while idx < n:
            pos = pos0 + idx
            if tst.in_tool:
                end = tst.active_tool_end
                if end is None:
                    break
                if len(end) == 1:
                    try:
                        end_idx = tok_list.index(end[0], idx)
                    except ValueError:
                        break
                    tst.in_tool, tst.active_tool_end = False, None
                    idx = end_idx + 1
                    continue
                if _advance_end(tst.tool_tail, tok_list[idx], end):
                    tst.in_tool, tst.active_tool_end = False, None
                idx += 1
                continue
            if tst.in_think:
                end = tst.active_think_end
                assert end is not None
                if len(end) == 1:
                    try:
                        end_idx = tok_list.index(end[0], idx)
                        slice_end = end_idx + 1
                        tst.in_think, tst.active_think_end = False, None
                    except ValueError:
                        slice_end = n
                    if not out_tok:
                        out_start = pos
                    out_tok.extend(tok_list[idx:slice_end])
                    idx = slice_end
                    continue
                emit_one(pos, tok_list[idx])
                idx += 1
                continue
            tid = tok_list[idx]
            idx += 1
            if not tst.buf:
                tst.buf_start = pos
            tst.buf.append(tid)
            while tst.buf:
                if tst.in_think:
                    b0, bpos = tst.buf.pop(0), tst.buf_start
                    tst.buf_start += 1
                    emit_one(bpos, b0)
                    continue
                key = tuple(tst.buf)
                if key in start_to_end:
                    tst.in_tool, tst.active_tool_end = True, start_to_end[key]
                    tst.tool_tail.clear()
                    tst.think_tail.clear()
                    tst.buf.clear()
                    flush_out()
                    events.append(("break",))
                    break
                if key in start_prefixes:
                    break
                b0, bpos = tst.buf.pop(0), tst.buf_start
                tst.buf_start += 1
                emit_one(bpos, b0)

        flush_out()
        tst.raw_pos = pos0 + n
        return events

    def finish(self, tst: ToolSpanState) -> List[Tuple[Any, ...]]:
        if not tst.buf:
            return []
        start, tok_arr = tst.buf_start, np.asarray(tst.buf, dtype=np.int64)
        tst.buf.clear()
        return [("data", start, tok_arr)]
