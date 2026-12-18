"""Cross-repo parity tests verifying 0-diff equivalence against msprobe token-only rare_chars."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

from rare_chars_monitor import RareDetector, Result
from rare_chars_monitor.vocab import load_vocab

_REPO_PARENT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_MSPROBE_PY = os.path.join(_REPO_PARENT, "msprobe", "python")
_MSPROBE_GOLDEN = os.path.join(
    _REPO_PARENT, "msprobe", "test", "msprobe_test", "response_anomaly_ut", "fixtures", "rare_chars_golden.json"
)
_TEST_DATA = os.path.join(_REPO_PARENT, "msprobe_test_data")


def _import_msprobe():
    if _MSPROBE_PY not in sys.path:
        sys.path.insert(0, _MSPROBE_PY)
    from msprobe.response_anomaly._rare_chars import RareCharDetector as MsRareDetector  # type: ignore[import-not-found]
    from msprobe.response_anomaly._vocab import load_vocab_bundle as ms_load_vocab  # type: ignore[import-not-found]

    return MsRareDetector, ms_load_vocab


def _run_stream(det: RareDetector, tok: np.ndarray, step: int) -> Result:
    st = det.start()
    res = None
    for i in range(0, len(tok), step):
        res = det.feed(st, tok[i : i + step])
        if res is not None:
            break
    return res or det.finish(st)


@pytest.mark.skipif(not os.path.isfile(_MSPROBE_GOLDEN), reason="sibling msprobe golden fixture not present")
def test_exact_parity_with_msprobe_frozen_golden(tmp_path):
    MsRareDetector, ms_load_vocab = _import_msprobe()
    with open(_MSPROBE_GOLDEN, encoding="utf-8") as f:
        data = json.load(f)

    dets = {}
    ms_dets = {}
    for corpus, info in data["mini_tokenizers"].items():
        d = tmp_path / corpus
        d.mkdir()
        (d / "tokenizer.json").write_text(json.dumps(info["tokenizer_json"]), encoding="utf-8")
        dets[corpus] = RareDetector(d)
        rt, _, rm, te = ms_load_vocab(str(d))
        ms_dets[corpus] = MsRareDetector(rt, rm, think_end=te)

        # Bit-for-bit table parity
        ours = dets[corpus].bundle.tables
        for key in ("rcls", "u8", "lcat_s", "fcat_s", "fch", "lch", "tf"):
            np.testing.assert_array_equal(ours[key], rt[key], err_msg=f"{corpus} table {key} mismatch")
        assert [ours["bytes"][i] for i in range(len(ours["bytes"]))] == [rt["bytes"][i] for i in range(len(rt["bytes"]))]

    for case in data["cases"]:
        corpus = case["corpus"]
        tok = np.asarray(case["tokens"], dtype=np.int64)
        exp_at, exp_reason = case["expected"]["intercept"]
        expected = Result(exp_at >= 0, exp_at, exp_reason)

        # Match msprobe RareCharDetector.detect()
        assert ms_dets[corpus].detect(tok) == (exp_at, exp_reason)

        # Match across all streaming chunk sizes
        for step in (1, 2, 3, 7, 64, len(tok)):
            got = _run_stream(dets[corpus], tok, step)
            assert got == expected, (case["name"], step, got, expected)

        # Match record_features GB scores to 1e-12
        feat_ours = dets[corpus].record_features(tok)
        feat_ms = ms_dets[corpus].record_features(tok)
        np.testing.assert_array_equal(feat_ours["gb"], feat_ms["gb"])
        for pos_s, exp_score in case["gb_scores"].items():
            assert float(feat_ours["gb"][int(pos_s)]) == pytest.approx(exp_score, abs=1e-12)


@pytest.mark.skipif(
    not (os.path.isdir(_MSPROBE_PY) and os.path.isdir(os.path.join(_TEST_DATA, "tokenizers", "qwen3"))),
    reason="sibling msprobe and msprobe_test_data not present",
)
@pytest.mark.parametrize("corpus", ["qwen3", "glm"])
def test_exact_bit_for_bit_table_and_dataset_parity_with_msprobe(corpus):
    MsRareDetector, ms_load_vocab = _import_msprobe()
    tok_dir = os.path.join(_TEST_DATA, "tokenizers", corpus)

    ours_det = RareDetector(tok_dir)
    rt, _, rm, te = ms_load_vocab(tok_dir)
    ms_det = MsRareDetector(rt, rm, think_end=te)

    # 1) Full 150k+ vocabulary tables must match msprobe bit-for-bit!
    assert ours_det.think_end == te
    assert ours_det.tool_spans == ms_det.tool_call_markers
    assert ours_det.think_pairs == ms_det.think_pairs
    for key in ("rcls", "u8", "lcat_s", "fcat_s", "fch", "lch", "tf"):
        np.testing.assert_array_equal(ours_det.bundle.tables[key], rt[key], err_msg=f"{corpus}:{key}")

    # 2) Every single rare_chars positive record in msprobe_test_data must match 0-diff!
    base = os.path.join(_TEST_DATA, "rare_chars", corpus)
    mm = np.load(os.path.join(base, "token_ids.npy"), mmap_mode="r")
    with open(os.path.join(base, "records.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    mismatches = []
    for idx, row in enumerate(rows):
        o, n = int(row["offset"]), int(row["n"])
        tok = np.asarray(mm[o : o + n], dtype=np.int64)
        ms_at, ms_reason = ms_det.detect(tok)
        ours_res = ours_det.detect(tok)
        if (ours_res.fired_at, ours_res.reason) != (ms_at, ms_reason):
            mismatches.append((row["sample_id"], (ms_at, ms_reason), (ours_res.fired_at, ours_res.reason)))
        # Also verify chunk-size invariance on a deterministic slice of records
        if idx < 25:
            for step in (1, 7, 64):
                stream_res = _run_stream(ours_det, tok, step)
                assert stream_res == ours_res, (row["sample_id"], step, stream_res, ours_res)

    assert not mismatches, f"{corpus}: {len(mismatches)} mismatches, first 3: {mismatches[:3]}"


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(_REPO_PARENT, "self_evolving_inference_detector", "src", "v35_detector", "tables")),
    reason="sibling self_evolving_inference_detector repo not present",
)
def test_v35_rare_npz_bundle_parity():
    v35_root = os.path.join(_REPO_PARENT, "self_evolving_inference_detector")
    v35_tables = os.path.join(v35_root, "src", "v35_detector", "tables")
    v35_golden = os.path.join(v35_root, "tests", "fixtures", "rc2t_golden.json")
    if not os.path.isfile(v35_golden):
        pytest.skip("rc2t_golden.json not present")

    think_ends = {"qwen3": 151668, "glm": 154842, "dsv4": None}
    with open(v35_golden, encoding="utf-8") as f:
        cases = json.load(f)["cases"]

    dets = {}
    for case in cases:
        corpus = case["corpus"]
        if corpus not in dets:
            dets[corpus] = RareDetector(
                os.path.join(v35_tables, f"{corpus}_rare.npz"),
                think_end=think_ends[corpus],
            )
        det = dets[corpus]
        tok = np.asarray(case["tokens"], dtype=np.int64)
        exp_at, exp_reason = case["expected"]["intercept"]
        # Note: msprobe fires bad_utf8 causally (pos+1) while v35 rc2t fires 1 token late (pos+2);
        # gb>3.85 & letter fires at the exact same position in both.
        if exp_reason != "bad_utf8":
            for step in (1, 7, 64, len(tok)):
                assert _run_stream(det, tok, step) == Result(exp_at >= 0, exp_at, exp_reason)
        feat = det.record_features(tok)
        for pos_s, exp_score in case["gb_scores"].items():
            assert float(feat["gb"][int(pos_s)]) == pytest.approx(exp_score, abs=1e-12)

