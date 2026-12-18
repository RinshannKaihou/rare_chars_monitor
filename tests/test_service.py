"""Tests for MonitorConfig, synchronous MonitorService, immediate interception, fail-open isolation, and logging."""

from __future__ import annotations

import logging

import pytest

from rare_chars_monitor import (
    DEFAULT_GB_THRESHOLD,
    DEFAULT_MODEL_PATH,
    MonitorConfig,
    MonitorService,
    RareDetector,
    load_env_config,
)


def _byte_encoder():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {b: chr(c) for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _bl(text: str) -> str:
    be = _byte_encoder()
    return "".join(be[b] for b in text.encode("utf-8"))


def _make_tokenizer():
    be = _byte_encoder()
    words = [f"Ġword{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}" for i in range(120)]
    vocab = {w: i for i, w in enumerate(words)}
    vocab["."] = 120
    vocab[be[0x80]] = 121
    vocab[_bl("醒")] = 122
    vocab["</think>"] = 123
    vocab["<tool_call>"] = 124
    vocab["</tool_call>"] = 125

    class VllmTokenizer:
        all_special_ids = [123, 124, 125]

        def get_vocab(self):
            return vocab

    return VllmTokenizer()


def test_env_config_validation(tmp_path):
    assert not load_env_config({}).enabled
    assert load_env_config({"RARE_MONITOR_MODE": "off"}).mode == "off"

    cfg = load_env_config(
        {
            "RARE_MONITOR_MODE": "intercept",
            "RARE_MONITOR_TOOL_CALL": "off",
            "RARE_MONITOR_THINK_END": "none",
            "RARE_MONITOR_GB_THRESHOLD": "4.25",
            "RARE_MONITOR_STOP_PREFIX": "custom_rare: ",
        }
    )
    assert cfg.enabled
    assert cfg.mode == "intercept"
    assert cfg.tool_spans_arg is None
    assert cfg.think_end is None
    assert cfg.gb_threshold == 4.25
    assert cfg.stop_prefix == "custom_rare: "
    assert cfg.model == DEFAULT_MODEL_PATH
    assert load_env_config({"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_MODEL": "rc2t"}).model == DEFAULT_MODEL_PATH
    assert load_env_config({"RARE_MONITOR_MODE": "intercept"}).gb_threshold == DEFAULT_GB_THRESHOLD

    for bad_env in (
        {"RARE_MONITOR_MODE": "invalid"},
        {"RARE_MONITOR_MODE": "shadow"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_TOOL_CALL": "yes"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_THINK_END": "-1"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_THINK_END": "abc"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_GB_THRESHOLD": "nan"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_GB_THRESHOLD": "inf"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_GB_THRESHOLD": "bad"},
        {"RARE_MONITOR_MODE": "intercept", "RARE_MONITOR_MODEL": str(tmp_path / "missing.npz")},
    ):
        with pytest.raises((ValueError, FileNotFoundError)):
            load_env_config(bad_env)


def test_sync_service_immediate_intercept_and_logging(caplog):
    tok_obj = _make_tokenizer()
    # 1) Immediate 0-delay bad_utf8 interception
    seq_u8 = [0, 1, 2, 121, 3, 4]
    caplog.set_level(logging.WARNING, logger="rare_chars_monitor")
    svc = MonitorService(MonitorConfig(mode="intercept"), tok_obj)
    svc.register("r_u8")
    stop = None
    seen = 0
    for t in seq_u8:
        seen += 1
        stop = svc.feed("r_u8", [t])
        if stop is not None:
            break
    svc.finish("r_u8", "stop")

    assert stop == "rare_chars_monitor: bad_utf8"
    assert seen == 4  # intercepted immediately on token 4 (zero 64-token lag!)
    assert svc.counters["intercepts"] == 1
    assert "intercept rare_chars alert: request_id=r_u8 fired_at=4 tokens_seen=4 reason=bad_utf8" in caplog.text

    # 2) Immediate 1-token look-ahead GBDT interception
    prefix = [i % 80 for i in range(180)] + [123] + [i % 80 for i in range(180)]
    seq_gb = prefix + [122, 120, 0, 1]
    det = RareDetector(tok_obj)
    expected = det.detect(seq_gb)
    assert expected.is_ill and expected.reason == "gb>3.85 & letter"

    svc.register("r_gb")
    stop_gb = None
    seen_gb = 0
    for i in range(0, len(seq_gb), 3):
        step = seq_gb[i : i + 3]
        seen_gb += len(step)
        stop_gb = svc.feed("r_gb", step)
        if stop_gb is not None:
            break
    svc.finish("r_gb", "stop")
    svc.close()

    assert stop_gb == "rare_chars_monitor: gb>3.85 & letter"
    assert expected.fired_at <= seen_gb < expected.fired_at + 3
    assert svc.counters["intercepts"] == 2
    assert f"intercept rare_chars alert: request_id=r_gb fired_at={expected.fired_at}" in caplog.text


def test_last_token_after_end_and_fail_open_isolation(caplog):
    tok_obj = _make_tokenizer()
    prefix = [i % 80 for i in range(180)] + [123] + [i % 80 for i in range(180)]
    seq_last = prefix + [122]  # rare han is the VERY LAST token -> triggers on finish() with nxt=-1

    caplog.set_level(logging.WARNING, logger="rare_chars_monitor")
    svc = MonitorService(MonitorConfig(mode="intercept", gb_threshold=1.5), tok_obj)
    svc.register("r_last")
    for t in seq_last:
        assert svc.feed("r_last", [t]) is None
    svc.finish("r_last", "stop")
    assert svc.counters["alerts_after_end"] == 1
    assert f"alert after_end: request_id=r_last fired_at={len(seq_last)}" in caplog.text

    # Fail-open: injected error on r_err must not break r_ok
    svc.register("r_err")
    svc.register("r_ok")
    bad_state = svc.states["r_err"]
    orig_feed = svc.det.feed

    def flaky_feed(st, chunk):
        if st is bad_state:
            raise RuntimeError("boom")
        return orig_feed(st, chunk)

    svc.det.feed = flaky_feed
    assert svc.feed("r_err", [0, 1]) is None
    assert svc.feed("r_ok", [0, 121]) == "rare_chars_monitor: bad_utf8"
    svc.finish("r_err", "length")
    svc.finish("r_ok", "stop")
    svc.close()

    assert svc.counters["errors"] == 1
    assert "fail-open error in feed for request r_err: RuntimeError: boom" in caplog.text
