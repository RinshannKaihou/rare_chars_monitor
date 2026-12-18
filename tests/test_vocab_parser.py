"""Tests for tokenizer parsing, vLLM tokenizer unwrapping, rare_chars tables, and model validation."""

from __future__ import annotations

import hashlib
import json
import zipfile

import numpy as np
import pytest

from rare_chars_monitor.vocab import (
    CI,
    DEFAULT_MODEL_PATH,
    VocabBundle,
    load_rare_model,
    load_safe_npz,
    load_vocab,
)


def _byte_encoder():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {b: chr(c) for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _bl(text: str) -> str:
    be = _byte_encoder()
    return "".join(be[b] for b in text.encode("utf-8"))


def _make_bytelevel_spec(*, extra_added=(), merges=()):
    vocab = {
        "!": 0,
        "Ġhello": 1,
        "Ġworld": 2,
        "123": 3,
        ".": 4,
        "Ċ": 5,            # '\n'
        "Ġ": 6,            # ' '
        "ã": 7,            # single UTF-8 lead byte 0xE3 -> partial UTF-8
        "Ģ": 8,            # byte 0x80 (Wait: let's also include exact 0x80 via _byte_encoder)
        _bl("中"): 9,
        _bl("醒"): 10,
        _bl("учрежден"): 11,
        "function": 12,
        "_": 13,
        "calls": 14,
        "Ġcalls": 15,
        "tool": 16,
        "tools": 17,
        "think": 18,
    }
    be = _byte_encoder()
    vocab[be[0x80]] = 8
    added = [
        {"id": 19, "content": "<think>", "special": True},
        {"id": 20, "content": "</think>", "special": True},
        {"id": 21, "content": "<tool_call>", "special": True},
        {"id": 22, "content": "</tool_call>", "special": True},
        *extra_added,
    ]
    return {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": list(merges)},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": added,
    }


def test_bundled_model_integrity_and_validation(tmp_path):
    model = load_rare_model()
    assert model.sha256 == "3bf0f708d36d5a232b47936cd1cea5e4b638e44ef32b593f7fcc374854e9b35a"
    with open(DEFAULT_MODEL_PATH, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == model.sha256
    assert len(model.gb_inputs) == 21
    assert model.uses_fsw is True
    assert model.cols is None
    assert load_rare_model(model) is model

    bad_trav = tmp_path / "trav.npz"
    with zipfile.ZipFile(bad_trav, "w") as zf:
        zf.writestr("../evil.npy", b"1234")
    with pytest.raises(ValueError, match="unsafe archive entry"):
        load_safe_npz(bad_trav)

    too_many = tmp_path / "many.npz"
    with zipfile.ZipFile(too_many, "w") as zf:
        for i in range(70):
            zf.writestr(f"a{i}.npy", b"1")
    with pytest.raises(ValueError, match="too many entries"):
        load_safe_npz(too_many)

    incomplete = tmp_path / "incomplete.npz"
    np.savez(incomplete, uni_cp=np.array([65], dtype=np.int32))
    with pytest.raises(ValueError, match="missing"):
        load_rare_model(incomplete)


def test_parse_bytelevel_json_and_auto_markers(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_make_bytelevel_spec()), encoding="utf-8")

    b = load_vocab(path)
    assert isinstance(b, VocabBundle)
    assert b.vocab_size == 23
    assert b.think_end == 20
    assert ((21,), (22,)) in b.tool_spans
    assert ((19,), (20,)) in b.think_pairs

    t = b.tables
    assert t["rcls"][0] == CI["space_punct"]
    assert t["rcls"][1] == CI["latin"]
    assert t["rcls"][3] == CI["digit"]
    assert t["rcls"][7] == CI["partial"] and t["u8"][7]
    assert t["rcls"][8] == CI["partial"] and t["u8"][8]
    assert t["rcls"][9] == CI["han"]
    assert t["rcls"][10] == CI["han"]
    assert t["rcls"][11] == CI["cyrillic"]
    assert t["rcls"][19] == CI["special"]
    assert t["tf"].dtype == np.float32
    assert t["tf"][-1, 0] == 31.0
    assert t["lcat_s"][-1] == 0 and t["fcat_s"][-1] == 0
    assert t["bytes"][1] == b" hello"
    assert t["bytes"][8] == b"\x80"
    assert t["bytes"][-1] == b"</tool_call>"
    assert len(t["bytes"][:3]) == 3


def test_parse_dsml_and_kimi_k3_multitoken_markers(tmp_path):
    base = _make_bytelevel_spec(
        extra_added=[
            {"id": 23, "content": "｜DSML｜", "special": False},
            {"id": 24, "content": "<dsml:", "special": False},
            {"id": 25, "content": "</dsml:", "special": False},
            {"id": 26, "content": "<|open|>", "special": True},
            {"id": 27, "content": "<|close|>", "special": True},
            {"id": 28, "content": "<|sep|>", "special": True},
        ],
    )
    v = base["model"]["vocab"]
    next_id = 29
    for ch in "fucntio_als":
        if ch not in v:
            v[ch] = next_id
            next_id += 1
    base["model"]["merges"] = [
        "f u", "fu n", "fun c", "func t", "funct i", "functi o", "functio n",
        "t o", "to o", "too l",
        "Ġ c", "Ġc a", "Ġca l", "Ġcal l", "Ġcall s",
        "c a", "ca l", "cal l", "call s",
    ]
    for tok_s in ("fu", "fun", "func", "funct", "functi", "functio", "to", "too", "ca", "cal", "call", "Ġc", "Ġca", "Ġcal", "Ġcall"):
        if tok_s not in v:
            v[tok_s] = next_id
            next_id += 1

    path = tmp_path / "dsml.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    b = load_vocab(path)
    assert ((26, 17, 28), (27, 17, 28)) in b.tool_spans
    assert ((26, 18, 28), (27, 18, 28)) in b.think_pairs
    assert ((23, 12, 13, 14), (23, 12, 13, 14)) in b.tool_spans
    assert ((23, 16, 13, 14), (23, 16, 13, 14)) in b.tool_spans
    assert ((23, 15), (23, 15)) in b.tool_spans
    assert ((24, 15), (25, 15)) in b.tool_spans


def test_parse_sentencepiece_wordpiece_and_model_dir(tmp_path):
    spm_spec = {
        "model": {
            "type": "Unigram",
            "vocab": [
                ["<unk>", 0.0],
                ["\u2581hello", -1.0],
                ["<0xE3>", -2.0],
                ["[TOOL_CALLS]", -3.0],
                ["[/THINK]", -3.0],
            ],
        },
        "decoder": {"type": "Sequence", "decoders": [{"type": "Metaspace"}, {"type": "ByteFallback"}]},
        "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
    }
    p_spm = tmp_path / "spm.json"
    p_spm.write_text(json.dumps(spm_spec), encoding="utf-8")
    b_spm = load_vocab(p_spm)
    assert b_spm.think_end == 4
    assert ((3,), None) in b_spm.tool_spans
    assert b_spm.tables["bytes"][1] == b" hello"
    assert b_spm.tables["bytes"][2] == b"\xe3" and b_spm.tables["u8"][2]

    wp_spec = {
        "model": {"type": "WordPiece", "vocab": {"[PAD]": 0, "hello": 1, "##world": 2, "##中": 3}},
        "added_tokens": [{"id": 0, "content": "[PAD]", "special": True}],
        "decoder": {"type": "WordPiece", "prefix": "##"},
    }
    p_wp = tmp_path / "wp.json"
    p_wp.write_text(json.dumps(wp_spec), encoding="utf-8")
    b_wp = load_vocab(p_wp)
    assert b_wp.tables["bytes"][1] == b" hello"
    assert b_wp.tables["bytes"][2] == b"world"
    assert b_wp.tables["rcls"][3] == CI["han"] and b_wp.tables["tf"][3, 3] == 0.0  # lead=False

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    dir_spec = {
        "model": {"type": "BPE", "vocab": {"Ġhi": 0, "think": 1, "<tool_call>": 2, "</tool_call>": 3, "</think>": 4}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(dir_spec), encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    "4": {"content": "</think>", "special": True},
                    "2": {"content": "<tool_call>", "special": True},
                    "3": {"content": "</tool_call>", "special": True},
                }
            }
        ),
        encoding="utf-8",
    )
    b_dir = load_vocab(model_dir)
    assert b_dir.think_end == 4
    assert ((2,), (3,)) in b_dir.tool_spans
    assert b_dir.tables["rcls"][4] == CI["special"]


def test_unwrap_vllm_tokenizer_wrappers_and_in_memory_backends():
    spec_str = json.dumps(_make_bytelevel_spec())

    class FakeBackend:
        def __init__(self, raw: str) -> None:
            self._raw = raw

        def to_str(self) -> str:
            return self._raw

        def get_vocab_size(self) -> int:
            return 23

    class FakeHFFast:
        def __init__(self) -> None:
            self.backend_tokenizer = FakeBackend(spec_str)
            self.all_special_ids = [19, 20, 21, 22]

    class FakeVllmCachedHfWrapper:
        def __init__(self, inner) -> None:
            self.tokenizer = inner
            self.all_special_ids = [19, 20, 21, 22]

    b = load_vocab(FakeVllmCachedHfWrapper(FakeHFFast()))
    assert b.think_end == 20
    assert ((21,), (22,)) in b.tool_spans

    class FakeTiktoken:
        def __init__(self) -> None:
            self._mergeable_ranks = {b" hello": 0, b" world": 1, b"\x80": 2, "醒".encode("utf-8"): 3}
            self._special_tokens = {"</think>": 4, "<tool_call>": 5, "</tool_call>": 6}

    b_tik = load_vocab(FakeTiktoken())
    assert b_tik.vocab_size == 7
    assert b_tik.think_end == 4
    assert ((5,), (6,)) in b_tik.tool_spans
    assert b_tik.tables["u8"][2] and b_tik.tables["rcls"][3] == CI["han"]

    class FakeSP:
        def GetPieceSize(self):
            return 4

        def IdToPiece(self, i):
            return ["<unk>", "\u2581hello", "<0x80>", "</think>"][i]

        def IsControl(self, i):
            return i in (0, 3)

    b_sp = load_vocab(FakeSP())
    assert b_sp.vocab_size == 4
    assert b_sp.think_end == 3
    assert b_sp.tables["u8"][2]

    class FakeSlow:
        all_special_ids = [2]

        def get_vocab(self):
            return {"Ġalpha": 0, "Ġbeta": 1, "</think>": 2}

    b_slow = load_vocab(FakeSlow())
    assert b_slow.vocab_size == 3
    assert b_slow.think_end == 2
    assert b_slow.tables["rcls"][0] == CI["latin"]


def test_load_raw_npz_and_think_end_override(tmp_path):
    p_json = tmp_path / "tok.json"
    p_json.write_text(json.dumps(_make_bytelevel_spec()), encoding="utf-8")
    b = load_vocab(p_json)

    by = b.tables["bytes"]
    chunks = [by[i] for i in range(len(by))]
    boff = np.r_[0, np.cumsum([len(c) for c in chunks])].astype(np.int64)
    bflat = np.frombuffer(b"".join(chunks), dtype=np.uint8)

    p_npz = tmp_path / "vocab_rare.npz"
    np.savez_compressed(
        p_npz,
        rcls=b.tables["rcls"],
        u8=b.tables["u8"],
        boff=boff,
        bflat=bflat,
        chat=np.array(False),
        think_end=np.array(20),
    )
    b_npz = load_vocab(p_npz)
    assert b_npz.think_end == 20
    assert ((21,), (22,)) in b_npz.tool_spans
    np.testing.assert_array_equal(b_npz.tables["tf"], b.tables["tf"])
    np.testing.assert_array_equal(b_npz.tables["lcat_s"], b.tables["lcat_s"])
    np.testing.assert_array_equal(b_npz.tables["fcat_s"], b.tables["fcat_s"])

    assert load_vocab(p_npz, think_end=None).think_end is None
    with pytest.raises(ValueError):
        load_vocab(p_npz, think_end=99999)
