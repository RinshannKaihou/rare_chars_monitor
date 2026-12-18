"""Bounded-state streaming rare-character and UTF-8 corruption detector (token-only, msprobe parity)."""

from __future__ import annotations

import codecs
from dataclasses import dataclass
import math
import os
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import core as C
from . import tool_spans as TS
from ..vocab.parser import load_vocab
from ..vocab.tables import (
    CI,
    CLASSES,
    COL,
    DEFAULT_MODEL_PATH,
    GB_INPUTS,
    LETTER_MASK,
    LETTER_SET,
    TOKF_COLS,
    PackedBytes,
    RareModel,
    VocabBundle,
)

_COL_PCLS = COL["pcls"]
_COL_NCLS = COL["ncls"]
_COL_PCAT = COL["pcat"]
_COL_NCAT = COL["ncat"]
_COL_FS = COL["fs"]
_COL_FSW = COL["fsw"]
_COL_ANSWER = COL["answer"]
_COL_BAD_U8 = COL["bad_utf8"]
_COL_U = COL["u"]
_COL_U_MEAN = COL["u_mean"]
_COL_CP = COL["cp"]
_COL_CN = COL["cn"]
_COL_C_LEN = COL["c_len"]
_TOKF_COLS_ARR = np.array(TOKF_COLS, dtype=np.int64)


@dataclass
class Result:
    is_ill: bool = False
    fired_at: int = -1          # 1-based original raw-token boundary at which the alert fired
    reason: str = ""


def _pad_sentinel(tables: Dict[str, Any]) -> Dict[str, Any]:
    """Build lightweight OOB-safe sentinel views without duplicating the large `tf` matrix."""
    rcls = tables["rcls"]
    v = len(rcls)
    sp_code = CI["special"]

    # Index layout for neighbor-indexed arrays (rcls_s, lcat_s, fcat_s):
    #   0..V-1 : valid tokenizer vocabulary IDs
    #   V      : OOB padded token sentinel (non-letter special, valid UTF-8, charcat=0)
    #   -1/V+1 : sequence boundary sentinel for prv/nxt (cls=31, charcat=0)
    # `tf`, `fch`, `lch` are only indexed by gated tokens (never OOB since rcls[V]=special, u8[V]=False).
    return {
        "rcls_s": np.concatenate((rcls, np.array([sp_code, 31], dtype=np.int8))),
        "u8": np.concatenate((tables["u8"], np.array([False], dtype=bool))),
        "bytes": tables["bytes"],
        "lcat_s": np.concatenate((tables["lcat_s"][:v], np.array([0, 0], dtype=np.int8))),
        "fcat_s": np.concatenate((tables["fcat_s"][:v], np.array([0, 0], dtype=np.int8))),
        "fch": tables["fch"],
        "lch": tables["lch"],
        "tf": tables["tf"],
    }


class State:
    """Strictly bounded per-request streaming state (< 2 KB regardless of output length)."""

    __slots__ = (
        "counts",
        "letters",
        "ring",
        "answer",
        "dec",
        "dec_pending",
        "prev",
        "hold_tok",
        "hold_u8",
        "hold_pos",
        "raw_pos",
        "done",
        "result",
        "_tool_state",
        "_x1",
    )

    def __init__(self, det: "RareDetector") -> None:
        self.counts = np.zeros(len(CLASSES), dtype=np.int64)
        self.letters: int = 0
        self.ring = bytearray()
        self.answer: bool = det.think_end is None
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.dec_pending: bool = False
        self.prev: int = -1
        self.hold_tok: int = -1
        self.hold_u8: bool = False
        self.hold_pos: int = 0
        self.raw_pos: int = 0
        self.done: bool = False
        self.result: Optional[Result] = None
        self._tool_state = det._tool_matcher.start() if det._tool_matcher is not None else None
        self._x1: Optional[np.ndarray] = None


class RareDetector:
    """Immutable, shareable streaming rare-character & UTF-8 corruption detector.

    Matches `msprobe.response_anomaly._rare_chars.RareCharDetector` with 0-diff parity:
      - `bad_utf8`: purely causal per-byte incremental UTF-8 check (`fired_at = pos + 1`, wins ties).
      - `gb>3.85 & letter`: 1-token right-neighbor look-ahead (`fired_at = min(pos + 2, seg_end)`).
      - OOB padded `lm_head` token IDs fail safe without raising `IndexError`.
    """

    def __init__(
        self,
        target: Any,
        model: RareModel | str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        gb_threshold: float = C.DEFAULT_GB_THRESHOLD,
        think_end: Any = "auto",
        tool_spans: Any = "auto",
        think_pairs: Any = "auto",
    ) -> None:
        if isinstance(gb_threshold, (bool, np.bool_)) or not isinstance(gb_threshold, (int, float, np.floating)):
            raise ValueError(f"gb_threshold must be a finite float, got {gb_threshold!r}")
        thr = float(gb_threshold)
        if not math.isfinite(thr):
            raise ValueError(f"gb_threshold must be a finite float, got {gb_threshold!r}")

        self.bundle: VocabBundle = load_vocab(target, model=model, think_end=think_end)
        self.model: RareModel = self.bundle.model
        self.vocab_size: int = self.bundle.vocab_size
        self.think_end: Optional[int] = self.bundle.think_end
        self.gb_threshold: float = thr
        self._gb_reason: str = C.format_gb_reason(thr)
        self.scorer: C.GBScorer = C.GBScorer(self.model)

        self._T: Dict[str, Any] = _pad_sentinel(self.bundle.tables)
        self._rcls: np.ndarray = self._T["rcls_s"]
        self._u8: np.ndarray = self._T["u8"]
        self._bytes: PackedBytes = self._T["bytes"]
        self._lcat_s: np.ndarray = self._T["lcat_s"]
        self._fcat_s: np.ndarray = self._T["fcat_s"]
        self._fch: np.ndarray = self._T["fch"]
        self._lch: np.ndarray = self._T["lch"]
        self._tf: np.ndarray = self._T["tf"]
        self._pv_pad: np.ndarray = self.model.pv_pad
        self._nx_pad: np.ndarray = self.model.nx_pad
        self._def_u: float = float(self.model.uni_default_u)
        self._uses_fsw: bool = self.model.uses_fsw

        self.tool_spans, self.think_pairs = TS.resolve_tool_spans(
            self.bundle.tool_spans,
            self.bundle.think_pairs,
            tool_spans=tool_spans,
            think_pairs=think_pairs,
            vocab_size=self.vocab_size,
        )
        self._tool_matcher: Optional[TS.ToolSpanMatcher] = (
            TS.ToolSpanMatcher(self.tool_spans, self.think_pairs, vocab_size=self.vocab_size)
            if self.tool_spans
            else None
        )

    def start(self) -> State:
        return State(self)

    def _clamp_arr(self, tok: np.ndarray) -> np.ndarray:
        v = self.vocab_size
        if not len(tok):
            return tok
        return np.where((tok >= 0) & (tok < v), tok, v) if (int(tok.min()) < 0 or int(tok.max()) >= v) else tok

    def _decide_held_one(self, st: State, nxt: int, lag: int) -> None:
        """Evaluate the currently held token against right neighbor `nxt` (-1 at segment end)."""
        h = st.hold_tok
        c = int(self._rcls[h])
        if not st.answer and self.think_end is not None and h == self.think_end:
            st.answer = True

        if c in LETTER_SET:
            st.counts[c] += 1
            st.letters += 1
            fs = float(st.counts[c]) / st.letters
            if fs < C.GB_GATE or st.hold_u8:
                x = st._x1
                if x is None:
                    x = st._x1 = np.empty(len(GB_INPUTS), dtype=np.float64)
                tf = self._tf
                x[_TOKF_COLS_ARR] = tf[h]
                if x[_COL_C_LEN] == 0.0:
                    x[_COL_U] = x[_COL_U_MEAN] = self._def_u
                prv = st.prev
                pc = int(self._lcat_s[prv])
                nc = int(self._fcat_s[nxt])
                x[_COL_PCLS] = self._rcls[prv]
                x[_COL_NCLS] = self._rcls[nxt]
                x[_COL_PCAT] = pc
                x[_COL_NCAT] = nc
                x[_COL_CP] = self._pv_pad[self._fch[h], pc]
                x[_COL_CN] = self._nx_pad[self._lch[h], nc]
                x[_COL_FS] = fs
                x[_COL_FSW] = (st.ring.count(c) + 1) / (len(st.ring) + 1) if self._uses_fsw else 1.0
                x[_COL_ANSWER] = 1.0 if st.answer else 0.0
                x[_COL_BAD_U8] = 1.0 if st.hold_u8 else 0.0
                if self.scorer.score_one(x) > self.gb_threshold:
                    st.result = Result(True, st.hold_pos + 1 + lag, self._gb_reason)
                    st.done = True
                    return
            if len(st.ring) >= C.WIN:
                del st.ring[0]
            st.ring.append(c)

        st.prev = h

    def _feed_one(self, st: State, pos: int, raw_tid: int) -> None:
        v = self.vocab_size
        t = raw_tid if 0 <= raw_tid < v else v

        cur_u8 = False
        if self._u8[t] or st.dec_pending:
            b = self._bytes[t] if t < v else b""
            cur_u8 = st.dec.decode(b).count("\ufffd") > b.decode("utf-8", "ignore").count("\ufffd")
            st.dec_pending = bool(st.dec.getstate()[0])
            if cur_u8:
                # bad_utf8 fires at pos + 1; any held token at pos - 1 would fire gb at (pos - 1) + 2 = pos + 1,
                # and bad_utf8 wins ties at the same fired_at.
                st.result = Result(True, pos + 1, "bad_utf8")
                st.done = True
                return

        if st.hold_tok >= 0:
            self._decide_held_one(st, t, lag=1)
            if st.done:
                return

        st.hold_tok = t
        st.hold_u8 = cur_u8
        st.hold_pos = pos

    def _feed_segment(self, st: State, orig_offset: int, seg_tok: np.ndarray) -> None:
        n = len(seg_tok)
        if st.done or not n:
            return
        if n == 1:
            self._feed_one(st, orig_offset, int(seg_tok[0]))
            return

        v = self.vocab_size
        idx = self._clamp_arr(seg_tok)

        # 1) Causal incremental UTF-8 verification across the incoming chunk.
        chunk_u8 = np.zeros(n, dtype=bool)
        need = self._u8[idx]
        if st.dec_pending or need.any():
            start_i = 0 if st.dec_pending else int(np.argmax(need))
            dec = st.dec
            pending = st.dec_pending
            u8_arr = self._u8
            by = self._bytes
            for i in range(start_i, n):
                t = int(idx[i])
                if u8_arr[t] or pending:
                    b = by[t] if t < v else b""
                    chunk_u8[i] = dec.decode(b).count("\ufffd") > b.decode("utf-8", "ignore").count("\ufffd")
                    pending = bool(dec.getstate()[0])
            st.dec_pending = pending

        u8_hits = np.flatnonzero(chunk_u8)
        u8_fired_at: Optional[int] = (orig_offset + int(u8_hits[0]) + 1) if len(u8_hits) else None

        # 2) Build decidable window [hold?, idx[0..n-2]] whose right neighbors are now known.
        h = 1 if st.hold_tok >= 0 else 0
        m = n - 1 + h
        bt = np.empty(m + 2, dtype=np.int64)
        bt[0] = st.prev
        if h:
            bt[1] = st.hold_tok
        bt[1 + h :] = idx
        dec_tok = bt[1 : 1 + m]
        dec_prv = bt[0:m]
        dec_nxt = bt[2 : 2 + m]
        dec_u8 = np.r_[st.hold_u8, chunk_u8[:-1]] if h else chunk_u8[:-1]
        dec_pos0 = st.hold_pos if h else orig_offset

        cls = self._rcls[dec_tok]
        isl = LETTER_MASK[cls]
        fs, st.letters = C.share_stream(cls, isl, st.counts, st.letters)

        answer = np.full(m, st.answer, dtype=bool)
        if not st.answer and self.think_end is not None:
            hit = np.flatnonzero(dec_tok == self.think_end)
            if len(hit):
                answer[int(hit[0]) :] = True
                st.answer = True

        gate = np.flatnonzero(((fs < C.GB_GATE) | dec_u8) & isl)
        gb_fired_at: Optional[int] = None
        if len(gate):
            hist = np.frombuffer(bytes(st.ring), dtype=np.uint8)
            fsw_vals = C.window_share_chunk(cls, isl, gate, hist) if self._uses_fsw else np.ones(len(gate))
            t_g = dec_tok[gate]
            pc = self._lcat_s[dec_prv[gate]]
            nc = self._fcat_s[dec_nxt[gate]]
            x_mat = np.empty((len(gate), len(GB_INPUTS)), dtype=np.float64)
            x_mat[:, _TOKF_COLS_ARR] = self._tf[t_g]
            no_text = x_mat[:, _COL_C_LEN] == 0.0
            if no_text.any():
                x_mat[no_text, _COL_U] = x_mat[no_text, _COL_U_MEAN] = self._def_u
            x_mat[:, _COL_PCLS] = self._rcls[dec_prv[gate]]
            x_mat[:, _COL_NCLS] = self._rcls[dec_nxt[gate]]
            x_mat[:, _COL_PCAT] = pc
            x_mat[:, _COL_NCAT] = nc
            x_mat[:, _COL_CP] = self._pv_pad[self._fch[t_g], pc]
            x_mat[:, _COL_CN] = self._nx_pad[self._lch[t_g], nc]
            x_mat[:, _COL_FS] = fs[gate]
            x_mat[:, _COL_FSW] = fsw_vals
            x_mat[:, _COL_ANSWER] = answer[gate]
            x_mat[:, _COL_BAD_U8] = dec_u8[gate]
            scores = self.scorer.score(x_mat)
            gb_hits = gate[scores > self.gb_threshold]
            if len(gb_hits):
                gb_fired_at = dec_pos0 + int(gb_hits[0]) + 2

        # Update bounded 64-letter ring with decided letter classes.
        lc = cls[isl]
        if len(lc):
            if len(lc) >= C.WIN:
                st.ring[:] = lc[-C.WIN :].astype(np.uint8).tobytes()
            else:
                st.ring.extend(lc.astype(np.uint8).tobytes())
                overflow = len(st.ring) - C.WIN
                if overflow > 0:
                    del st.ring[:overflow]

        # 3) Arbitrate earliest fired_at (bad_utf8 wins ties).
        if u8_fired_at is not None and (gb_fired_at is None or u8_fired_at <= gb_fired_at):
            st.result = Result(True, u8_fired_at, "bad_utf8")
            st.done = True
            return
        if gb_fired_at is not None:
            st.result = Result(True, gb_fired_at, self._gb_reason)
            st.done = True
            return

        st.prev = int(bt[m])
        st.hold_tok = int(bt[m + 1])
        st.hold_u8 = bool(chunk_u8[-1])
        st.hold_pos = orig_offset + n - 1

    def _break_segment(self, st: State) -> None:
        """Flush held tail token with nxt=-1 and disconnect seam across tool_call boundary.

        Preserves cumulative letter counts (`counts`, `letters`), `ring` (64-letter history), and `answer`.
        """
        if not st.done and st.hold_tok >= 0:
            self._decide_held_one(st, nxt=-1, lag=0)
        st.prev = -1
        st.hold_tok = -1
        st.hold_u8 = False
        st.dec.reset()
        st.dec_pending = False

    def feed(self, st: State, tokens: Sequence[int] | np.ndarray) -> Optional[Result]:
        if st.done:
            return st.result

        # Allocation-free scalar fast path for single-token decode steps (99% of online vLLM steps).
        if isinstance(tokens, (list, tuple)):
            n_in = len(tokens)
            if n_in == 0:
                return st.result
            if n_in == 1:
                t0 = tokens[0]
                if isinstance(t0, (int, np.integer)) and not isinstance(t0, (bool, np.bool_)):
                    tid = int(t0)
                    if self._tool_matcher is None:
                        pos = st.raw_pos
                        st.raw_pos = pos + 1
                        self._feed_one(st, pos, tid)
                        return st.result
                    assert st._tool_state is not None
                    fast = self._tool_matcher.try_fast_one(st._tool_state, tid)
                    if fast is not None:
                        if fast[0] >= 0:
                            self._feed_one(st, fast[0], fast[1])
                        return st.result

        tok = np.asarray(tokens, dtype=np.int64)
        if tok.ndim != 1:
            raise ValueError(f"tokens must be a 1D sequence of token IDs, got shape {tok.shape}")
        n = len(tok)
        if not n:
            return st.result

        if self._tool_matcher is None:
            pos0 = st.raw_pos
            st.raw_pos = pos0 + n
            self._feed_segment(st, pos0, tok)
            return st.result

        assert st._tool_state is not None
        for ev in self._tool_matcher.feed(st._tool_state, tok):
            if st.done:
                break
            if ev[0] == "break":
                self._break_segment(st)
            else:
                self._feed_segment(st, ev[1], ev[2])
        return st.result

    def finish(self, st: State) -> Result:
        if not st.done:
            if self._tool_matcher is not None:
                assert st._tool_state is not None
                for ev in self._tool_matcher.finish(st._tool_state):
                    if st.done:
                        break
                    self._feed_segment(st, ev[1], ev[2])
            if not st.done and st.hold_tok >= 0:
                self._decide_held_one(st, nxt=-1, lag=0)
                st.hold_tok = -1
                st.hold_u8 = False
        st.done = True
        return st.result if st.result is not None else Result()

    def detect(self, tokens: Sequence[int] | np.ndarray) -> Result:
        """Convenience whole-sequence detection wrapper guaranteed identical to streaming."""
        st = self.start()
        return self.feed(st, tokens) or self.finish(st)

    def record_features(self, tokens: Sequence[int] | np.ndarray) -> Dict[str, np.ndarray]:
        """Extract full-sequence features (`fs`, `cls`, `letter`, `bad_utf8`, `answer`, `gb`) matching msprobe."""
        tok = np.asarray(tokens, dtype=np.int64)
        if tok.ndim != 1:
            raise ValueError(f"tokens must be a 1D sequence of token IDs, got shape {tok.shape}")
        n = len(tok)
        if not n:
            return {
                "fs": np.zeros(0, dtype=np.float64),
                "cls": np.zeros(0, dtype=np.int8),
                "letter": np.zeros(0, dtype=bool),
                "bad_utf8": np.zeros(0, dtype=bool),
                "answer": np.zeros(0, dtype=bool),
                "gb": np.zeros(0, dtype=np.float64),
            }

        v = self.vocab_size
        idx = self._clamp_arr(tok)
        cls = self._rcls[idx]
        isl = LETTER_MASK[cls]
        counts = np.zeros(len(CLASSES), dtype=np.int64)
        fs, _ = C.share_stream(cls, isl, counts, 0)
        prv = np.r_[-1, idx[:-1]]
        nxt = np.r_[idx[1:], -1]

        bad_utf8 = np.zeros(n, dtype=bool)
        need = self._u8[idx]
        if need.any():
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            pending = False
            u8_arr = self._u8
            by = self._bytes
            for i in range(int(np.argmax(need)), n):
                t = int(idx[i])
                if u8_arr[t] or pending:
                    b = by[t] if t < v else b""
                    bad_utf8[i] = dec.decode(b).count("\ufffd") > b.decode("utf-8", "ignore").count("\ufffd")
                    pending = bool(dec.getstate()[0])

        answer = np.ones(n, dtype=bool) if self.think_end is None else np.zeros(n, dtype=bool)
        if self.think_end is not None:
            hit = np.flatnonzero(idx == self.think_end)
            if len(hit):
                answer[int(hit[0]) :] = True

        gb = np.full(n, -np.inf, dtype=np.float64)
        gate = np.flatnonzero((fs < C.GB_GATE) | bad_utf8)
        if len(gate):
            t_g = idx[gate]
            pc = self._lcat_s[prv[gate]]
            nc = self._fcat_s[nxt[gate]]
            x_mat = np.empty((len(gate), len(GB_INPUTS)), dtype=np.float64)
            x_mat[:, _TOKF_COLS_ARR] = self._tf[t_g]
            no_text = x_mat[:, _COL_C_LEN] == 0.0
            if no_text.any():
                x_mat[no_text, _COL_U] = x_mat[no_text, _COL_U_MEAN] = self._def_u
            x_mat[:, _COL_PCLS] = self._rcls[prv[gate]]
            x_mat[:, _COL_NCLS] = self._rcls[nxt[gate]]
            x_mat[:, _COL_PCAT] = pc
            x_mat[:, _COL_NCAT] = nc
            x_mat[:, _COL_CP] = self._pv_pad[self._fch[t_g], pc]
            x_mat[:, _COL_CN] = self._nx_pad[self._lch[t_g], nc]
            x_mat[:, _COL_FS] = fs[gate]
            x_mat[:, _COL_FSW] = (
                C.window_share_chunk(cls, isl, gate, np.zeros(0, dtype=np.uint8))
                if self._uses_fsw
                else np.ones(len(gate))
            )
            x_mat[:, _COL_ANSWER] = answer[gate]
            x_mat[:, _COL_BAD_U8] = bad_utf8[gate]
            gb[gate] = self.scorer.score(x_mat)

        return {
            "fs": fs,
            "cls": cls,
            "letter": isl,
            "bad_utf8": bad_utf8,
            "answer": answer,
            "gb": gb,
        }
