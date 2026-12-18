"""Tests for streaming RareDetector: chunk invariance, causal bad_utf8, tool_spans, OOB safety, bounded memory, and scorer."""

from __future__ import annotations

import json
import sys
import tracemalloc

import numpy as np
import pytest

from rare_chars_monitor import RareDetector, Result
from rare_chars_monitor.detector.core import GBScorer
from rare_chars_monitor.vocab import load_rare_model


def _byte_encoder():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {b: chr(c) for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _bl(text: str) -> str:
    be = _byte_encoder()
    return "".join(be[b] for b in text.encode("utf-8"))


def _make_synth_tokenizer(tmp_path):
    be = _byte_encoder()
    vocab = {be[b]: b for b in range(256)}
    nxt = 256
    words = [
        " the", " answer", " is", " clear", " and", " concise", " for", " this", " problem", " statement",
        " with", " good", " structure", " such", " as", " policy", " market", " data", " system", " value",
        "醒", "龘", "中", "учрежден",
    ]
    for w in words:
        piece = _bl(w)
        if piece not in vocab:
            vocab[piece] = nxt
            nxt += 1
    added = []
    for sp in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        added.append({"id": nxt, "content": sp, "special": False})
        nxt += 1
    spec = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": added,
    }
    path = tmp_path / "tok.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    all_map = {**vocab, **{a["content"]: a["id"] for a in added}}

    def tid(text: str) -> int:
        if text in all_map:
            return all_map[text]
        return all_map[_bl(text)]

    return path, tid, be


def _run_chunked(det: RareDetector, seq, chunk_sizes) -> Result:
    st = det.start()
    i = 0
    idx = 0
    seq_list = list(seq)
    while i < len(seq_list):
        k = chunk_sizes[idx % len(chunk_sizes)]
        idx += 1
        res = det.feed(st, seq_list[i : i + k])
        i += k
        if res is not None:
            return res
    return det.finish(st)


def test_chunk_size_invariance_utf8_and_gb(tmp_path):
    path, tid, be = _make_synth_tokenizer(tmp_path)
    det = RareDetector(path)
    w_pool = [tid(w) for w in (" the", " answer", " is", " clear", " and", " concise", " for", " this", " problem", " statement")]
    dot = tid(".")
    space = tid(" ")
    lone = tid(be[0x80])
    c2, a2 = tid(be[0xC2]), tid(be[0xA2])
    zhong_bytes = [tid(be[b]) for b in "中".encode("utf-8")]
    rare_han = tid("醒")
    rare_cyr = tid("учрежден")
    th_e = tid("</think>")

    # 1) Empty, single, clean, valid split UTF-8, trailing incomplete lead byte -> clean
    assert det.detect([]) == Result()
    assert det.detect([w_pool[0]]) == Result()
    assert det.detect(w_pool * 20) == Result()
    assert det.detect(w_pool[:3] + zhong_bytes + [dot]) == Result()
    assert det.detect(w_pool[:3] + [c2, a2] + [dot]) == Result()
    assert det.detect(w_pool[:3] + [c2]) == Result()  # trailing incomplete prefix at EOF is NOT bad_utf8
    for sizes in ([1], [2], [3], [1, 2, 5]):
        assert _run_chunked(det, w_pool[:3] + zhong_bytes + [dot], sizes) == Result()

    # 2) Causal bad_utf8 fires immediately at pos+1 regardless of trailing tokens or chunking
    assert det.detect([lone]) == Result(True, 1, "bad_utf8")
    assert det.detect([lone, space, w_pool[0]]) == Result(True, 1, "bad_utf8")
    assert det.detect([space, lone]) == Result(True, 2, "bad_utf8")
    assert det.detect([space, lone, space]) == Result(True, 2, "bad_utf8")
    for sizes in ([1], [2], [1, 3], [10]):
        assert _run_chunked(det, [w_pool[0], w_pool[1], lone, space, w_pool[2]], sizes) == Result(True, 3, "bad_utf8")
        # Incomplete lead byte followed by ASCII -> bad_utf8 fires at ASCII token
        assert _run_chunked(det, [w_pool[0], c2, space, w_pool[1]], sizes) == Result(True, 3, "bad_utf8")

    # 3) GBDT rare_chars fires at pos+2 identically across all chunk sizes
    prefix = w_pool * 18 + [th_e] + w_pool * 18
    for glitch in (rare_han, rare_cyr):
        seq_mid = prefix + [glitch, dot, w_pool[0]]
        r_full = det.detect(seq_mid)
        assert r_full == Result(True, len(prefix) + 2, "gb>3.85 & letter")
        for sizes in ([1], [2], [3], [1, 2, 4, 7], [64], [len(seq_mid)]):
            assert _run_chunked(det, seq_mid, sizes) == r_full

    # 4) Last-token flush (nxt=-1, lag=0 -> fired_at = len(seq)) across all chunk sizes with custom threshold
    det_eof = RareDetector(path, gb_threshold=1.5)
    seq_last = prefix + [rare_cyr]
    r_last = det_eof.detect(seq_last)
    assert r_last == Result(True, len(prefix) + 1, "gb>1.50 & letter")
    for sizes in ([1], [2], [7], [64], [len(seq_last)]):
        assert _run_chunked(det_eof, seq_last, sizes) == r_last


def test_tie_break_between_gb_and_bad_utf8_across_chunk_sizes(tmp_path):
    path, tid, be = _make_synth_tokenizer(tmp_path)
    det = RareDetector(path)
    w_pool = [tid(w) for w in (" the", " answer", " is", " clear", " and", " concise", " for", " this", " problem", " statement")]
    lone = tid(be[0x80])
    rare_han = tid("醒")
    th_e = tid("</think>")
    prefix = w_pool * 18 + [th_e] + w_pool * 18

    # glitch at idx P (gb fired_at = P+2) immediately followed by lone at idx P+1 (bad_utf8 fired_at = P+2):
    # tie at P+2 -> bad_utf8 MUST win across EVERY chunk size!
    seq_tie = prefix + [rare_han, lone, w_pool[0]]
    p = len(prefix)
    for sizes in ([1], [2], [3], [1, 2, 5], [64], [len(seq_tie)]):
        assert _run_chunked(det, seq_tie, sizes) == Result(True, p + 2, "bad_utf8")

    # glitch at idx P (gb fired_at = P+2) followed by normal dot at P+1, then lone at P+2 (bad_utf8 fired_at = P+3):
    # gb fires strictly earlier (P+2 < P+3) -> gb MUST win across EVERY chunk size!
    seq_gb_first = prefix + [rare_han, tid("."), lone, w_pool[0]]
    for sizes in ([1], [2], [3], [1, 2, 5], [64], [len(seq_gb_first)]):
        assert _run_chunked(det, seq_gb_first, sizes) == Result(True, p + 2, "gb>3.85 & letter")


def test_tool_span_exclusion_think_protection_and_seam_disconnect(tmp_path):
    path, tid, be = _make_synth_tokenizer(tmp_path)
    det_excl = RareDetector(path, tool_spans="auto")
    det_off = RareDetector(path, tool_spans=None)
    w_pool = [tid(w) for w in (" the", " answer", " is", " clear", " and", " concise", " for", " this", " problem", " statement")]
    th_s, th_e = tid("<think>"), tid("</think>")
    tc_s, tc_e = tid("<tool_call>"), tid("</tool_call>")
    lone, c2, a2 = tid(be[0x80]), tid(be[0xC2]), tid(be[0xA2])
    rare_han, dot = tid("醒"), tid(".")

    # 1) bad_utf8 and rare_chars inside <tool_call>...</tool_call> skipped (including literal </think> inside tool args)
    wrapped = w_pool * 20 + [th_e] + w_pool * 5 + [tc_s, lone, th_e, rare_han, dot, tc_e] + w_pool * 5
    for sizes in ([1], [3], [17], [len(wrapped)]):
        assert _run_chunked(det_excl, wrapped, sizes) == Result()
    assert det_off.detect(wrapped).is_ill

    # 2) Quoted <tool_call> inside explicit <think>...</think> is protected (NOT skipped)
    in_think = [th_s, w_pool[0], tc_s, w_pool[1], lone, w_pool[2], th_e]
    for sizes in ([1], [2], [4], [len(in_think)]):
        assert _run_chunked(det_excl, in_think, sizes) == Result(True, 5, "bad_utf8")

    # 3) UTF-8 seam disconnect across tool_call: [c2, <tool_call>, w0, </tool_call>, a2] -> bad_utf8 at 5
    seam = [c2, tc_s, w_pool[0], tc_e, a2]
    for sizes in ([1], [2], [3], [len(seam)]):
        assert _run_chunked(det_excl, seam, sizes) == Result(True, 5, "bad_utf8")

    # 4) Seam disconnect + cumulative counts/answer preservation across tool_call:
    #    - Immediately after </tool_call>, prv=-1 (disconnected seam) does NOT bridge onto the pre-tool Latin word.
    #    - After 1 Latin word post-tool, preserved counts (fs < 0.05) + answer=True let rare_han fire at exact orig pos!
    prefix = w_pool * 18 + [th_e] + w_pool * 10
    seam_disconnected = prefix + [tc_s, w_pool[0], tc_e, rare_han, dot]
    assert det_excl.detect(seam_disconnected) == Result()
    assert det_excl.detect([w_pool[0], rare_han, dot]) == Result()  # without preserved prefix counts, fs=0.5 -> clean
    after_tool = prefix + [tc_s, w_pool[0], tc_e, w_pool[0], rare_han, dot]
    expected_at = len(prefix) + 4 + 2  # orig pos of rare_han is len(prefix)+4 -> fired_at = +2
    for sizes in ([1], [2], [5], [64], [len(after_tool)]):
        assert _run_chunked(det_excl, after_tool, sizes) == Result(True, expected_at, "gb>3.85 & letter")

    # 5) Glitch as the LAST token right before <tool_call> flushes with nxt=-1 and lag=0 (exact boundary coordinate)
    det_low = RareDetector(path, gb_threshold=1.5, tool_spans="auto")
    before_tool = prefix + [tid("учрежден"), tc_s, w_pool[0], tc_e] + w_pool * 3
    for sizes in ([1], [2], [5], [64], [len(before_tool)]):
        assert _run_chunked(det_low, before_tool, sizes) == Result(True, len(prefix) + 1, "gb>1.50 & letter")


def test_oob_padded_token_ids_fail_safe(tmp_path):
    path, tid, be = _make_synth_tokenizer(tmp_path)
    det = RareDetector(path)
    w_pool = [tid(w) for w in (" the", " answer", " is", " clear")]
    c2 = tid(be[0xC2])
    v = det.vocab_size

    seq = w_pool * 10 + [999_999, -5, v, w_pool[0], c2, v + 10, w_pool[1]]
    for sizes in ([1], [2], [7], [len(seq)]):
        res = _run_chunked(det, seq, sizes)
        assert isinstance(res, Result)
    # Also verify record_features handles OOB safely
    feats = det.record_features([w_pool[0], 999_999, -1, w_pool[1]])
    assert len(feats["gb"]) == 4


def test_per_request_state_memory_is_bounded(tmp_path):
    path, tid, _ = _make_synth_tokenizer(tmp_path)
    det = RareDetector(path)
    w_pool = np.array([tid(w) for w in (" the", " answer", " is", " clear", " and", " concise")], dtype=np.int64)
    tc_s, tc_e = tid("<tool_call>"), tid("</tool_call>")
    rng = np.random.default_rng(7)
    stream = rng.choice(w_pool, size=20_000)

    tracemalloc.start()
    try:
        st = det.start()
        for i in range(0, 5_000, 64):
            det.feed(st, stream[i : i + 64])
        mem_5k = tracemalloc.get_traced_memory()[0]
        for i in range(5_000, 20_000, 64):
            det.feed(st, stream[i : i + 64])
        mem_20k = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    assert len(st.ring) <= 64
    assert mem_20k - mem_5k < 8 * 1024
    assert sys.getsizeof(st) < 512

    # Also bounded across 50 tool calls
    st2 = det.start()
    for _ in range(50):
        det.feed(st2, np.concatenate([w_pool, [tc_s], w_pool, [tc_e]]))
    assert len(st2.ring) <= 64


def test_gb_scorer_quickscorer_and_heap_fallback_exact_parity():
    model = load_rare_model()
    scorer = GBScorer(model)
    assert scorer._use_quick is True

    rng = np.random.default_rng(123)
    x_mat = rng.normal(size=(500, 21))
    for c in (0, 1, 2, 3, 4, 6, 7):
        x_mat[:, c] = rng.integers(0, 32, size=500)

    s_quick = scorer.score(x_mat)
    s_heap = scorer._heap_score(x_mat)
    s_one = np.array([scorer.score_one(x_mat[i]) for i in range(50)])
    np.testing.assert_array_equal(s_quick, s_heap)
    np.testing.assert_array_equal(s_one, s_heap[:50])

    # Force fallback path and verify identical scores
    scorer._use_quick = False
    np.testing.assert_array_equal(scorer.score(x_mat), s_heap)
    assert scorer.score_one(x_mat[0]) == s_heap[0]


def test_multitoken_kimi_k3_xtml_and_dsml_streaming_invariance(tmp_path):
    # Kimi-K3 XTML: <|open|>tools<|sep|> .. <|close|>tools<|sep|>, <|open|>think<|sep|> .. <|close|>think<|sep|>
    k3_spec = {
        "model": {
            "type": "Unigram",
            "vocab": [
                ["<|open|>", 0.0],
                ["<|close|>", 0.0],
                ["<|sep|>", 0.0],
                ["tools", 0.0],
                ["think", 0.0],
                ["answer", 0.0],
                ["\u2581hello", -1.0],
                ["\u2581world", -1.0],
                ["<0x80>", -5.0],
            ],
        },
        "added_tokens": [
            {"id": 0, "content": "<|open|>", "special": False},
            {"id": 1, "content": "<|close|>", "special": False},
            {"id": 2, "content": "<|sep|>", "special": False},
        ],
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
            ],
        },
    }
    k3_path = tmp_path / "k3.json"
    k3_path.write_text(json.dumps(k3_spec), encoding="utf-8")
    det_k3 = RareDetector(k3_path)
    assert det_k3.tool_spans == (((0, 3, 2), (1, 3, 2)),)
    assert det_k3.think_pairs == (((0, 4, 2), (1, 4, 2)),)

    # Non-tool <|open|>answer<|sep|> passes through; <|open|>tools<|sep|> skips bad_utf8; trailing <|open|> flushes cleanly
    seq_clean = [0, 5, 2, 6, 7, 0, 3, 2, 8, 1, 3, 2, 6, 7, 0]
    for sizes in ([1], [2], [3], [5], [len(seq_clean)]):
        assert _run_chunked(det_k3, seq_clean, sizes) == Result()

    # Quoted <|open|>tools<|sep|> inside <|open|>think<|sep|> is protected -> catches bad_utf8 at exact 1-based pos 7
    seq_in_think = [0, 4, 2, 0, 3, 2, 8, 6, 1, 4, 2]
    for sizes in ([1], [2], [4], [len(seq_in_think)]):
        assert _run_chunked(det_k3, seq_in_think, sizes) == Result(True, 7, "bad_utf8")

    # Overlapping partial prefix right before real tool span + bad_utf8 after tool + trailing partial prefix
    seq_overlap = [6, 0, 0, 3, 2, 8, 7, 1, 3, 2, 6, 8, 0]
    for sizes in ([1], [2], [3], [5], [len(seq_overlap)]):
        assert _run_chunked(det_k3, seq_overlap, sizes) == Result(True, 12, "bad_utf8")

