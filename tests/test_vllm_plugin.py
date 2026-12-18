"""End-to-end plug-and-play tests for the vLLM V1 general plugin, OutputProcessor hooks, and coexistence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
import tomllib
from typing import Any, List, Optional

import numpy as np
import pytest

from rare_chars_monitor.config import MonitorConfig
from rare_chars_monitor.vllm_plugin import install_on_class, register, reset
from rare_chars_monitor.vllm_plugin.output_processor import _CTX_ATTR


def _byte_encoder():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {b: chr(c) for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _bl(text: str) -> str:
    be = _byte_encoder()
    return "".join(be[b] for b in text.encode("utf-8"))


class FinishReason:
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"


class SlotsDetokenizer:
    """Mimics vLLM's FastIncrementalDetokenizer using __slots__ (no __dict__)."""

    __slots__ = ("token_ids", "output_text", "_stop_at_len", "_stop_str")

    def __init__(self, stop_at_len: Optional[int] = None, stop_str: Optional[str] = None) -> None:
        self.token_ids: List[int] = []
        self.output_text: str = ""
        self._stop_at_len = stop_at_len
        self._stop_str = stop_str

    @property
    def output_token_ids(self) -> List[int]:
        return self.token_ids

    def num_output_tokens(self) -> int:
        return len(self.token_ids)

    def get_next_output_text(self, finished: bool, delta: bool) -> str:
        return self.output_text

    def update(self, new_token_ids: List[int], stop_terminated: bool) -> Optional[str]:
        if not new_token_ids:
            return None
        self.token_ids.extend(new_token_ids)
        self.output_text += f"[{len(new_token_ids)}]"
        if self._stop_at_len is not None and len(self.token_ids) >= self._stop_at_len:
            return self._stop_str
        return None


@dataclass
class FakeRequestOutput:
    request_id: str
    finished: bool
    finish_reason: Optional[str]
    stop_reason: Optional[str]
    token_ids: List[int]


@dataclass
class FakeOutputProcessorOutput:
    request_outputs: List[FakeRequestOutput]
    reqs_to_abort: List[str]


@dataclass
class FakeEngineCoreOutput:
    request_id: str
    new_token_ids: List[int]
    finish_reason: Optional[str] = None
    stop_reason: Optional[str] = None

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


class FakeRequestState:
    def __init__(
        self,
        request_id: str,
        detokenizer: Any,
        *,
        external_req_id: Optional[str] = None,
        queue: Optional[List[FakeRequestOutput]] = None,
    ) -> None:
        self.request_id = request_id
        self.detokenizer = detokenizer
        self.external_req_id = external_req_id
        self.queue = queue
        self.errors: List[Exception] = []

    def _new_completion_output(
        self,
        token_ids: List[int],
        finish_reason: Optional[str],
        stop_reason: Optional[str],
    ) -> FakeRequestOutput:
        finished = finish_reason is not None
        return FakeRequestOutput(
            self.request_id,
            finished,
            str(finish_reason) if finished else None,
            stop_reason if finished else None,
            token_ids,
        )


@dataclass
class FakeEngineCoreRequest:
    request_id: str
    external_req_id: Optional[str] = None
    pooling: bool = False
    stop_at_len: Optional[int] = None
    stop_str: Optional[str] = None
    queue: Optional[List[FakeRequestOutput]] = None


class FakeOutputProcessor:
    """Mirrors vLLM V1 OutputProcessor control flow for AsyncLLM and LLMEngine."""

    def __init__(self, tokenizer: Any, *, log_stats: bool = False) -> None:
        self.tokenizer = tokenizer
        self.log_stats = log_stats
        self.request_states: dict[str, FakeRequestState] = {}
        self.external_req_ids: defaultdict[str, List[str]] = defaultdict(list)

    def add_request(self, request: FakeEngineCoreRequest) -> None:
        detok = None if request.pooling else SlotsDetokenizer(request.stop_at_len, request.stop_str)
        state = FakeRequestState(
            request.request_id,
            detok,
            external_req_id=request.external_req_id,
            queue=request.queue,
        )
        self.request_states[request.request_id] = state
        if request.external_req_id:
            self.external_req_ids[request.external_req_id].append(request.request_id)

    def process_outputs(self, engine_core_outputs: List[FakeEngineCoreOutput]) -> FakeOutputProcessorOutput:
        request_outputs: List[FakeRequestOutput] = []
        reqs_to_abort: List[str] = []
        for eco in engine_core_outputs:
            req_id = eco.request_id
            req_state = self.request_states.get(req_id)
            if req_state is None:
                continue
            finish_reason = eco.finish_reason
            stop_reason = eco.stop_reason
            if req_state.detokenizer is not None:
                stop_string = req_state.detokenizer.update(eco.new_token_ids, finish_reason == FinishReason.STOP)
                if stop_string:
                    finish_reason = FinishReason.STOP
                    stop_reason = stop_string
                out_ids = list(req_state.detokenizer.output_token_ids)
                _ = req_state.detokenizer.get_next_output_text(finish_reason is not None, True)
                ro = req_state._new_completion_output(out_ids, finish_reason, stop_reason)
            else:
                out_ids = list(eco.new_token_ids)
                finished = finish_reason is not None
                ro = FakeRequestOutput(req_id, finished, finish_reason, stop_reason, out_ids)

            finished = ro.finished
            if req_state.queue is not None:
                req_state.queue.append(ro)
            else:
                request_outputs.append(ro)

            if finished:
                self.request_states.pop(req_id, None)
                if req_state.external_req_id and req_id in self.external_req_ids[req_state.external_req_id]:
                    self.external_req_ids[req_state.external_req_id].remove(req_id)
                    if not self.external_req_ids[req_state.external_req_id]:
                        del self.external_req_ids[req_state.external_req_id]
                if not eco.finished:
                    reqs_to_abort.append(req_id)

        return FakeOutputProcessorOutput(request_outputs=request_outputs, reqs_to_abort=reqs_to_abort)

    def abort_requests(self, request_ids) -> List[str]:
        aborted: List[str] = []
        for rid in request_ids:
            st = self.request_states.pop(rid, None)
            if st is not None:
                aborted.append(rid)
                if st.external_req_id and rid in self.external_req_ids[st.external_req_id]:
                    self.external_req_ids[st.external_req_id].remove(rid)
                    if not self.external_req_ids[st.external_req_id]:
                        del self.external_req_ids[st.external_req_id]
            elif child_ids := self.external_req_ids.pop(rid, []):
                for cid in child_ids:
                    if self.request_states.pop(cid, None) is not None:
                        aborted.append(cid)
        return aborted

    def propagate_error(self, exc: Exception) -> None:
        for st in self.request_states.values():
            st.errors.append(exc)


def _make_processor_cls():
    class Proc(FakeOutputProcessor):
        pass

    return Proc


def _fake_vllm_tokenizer():
    be = _byte_encoder()
    vocab = {f"Ġtok{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}": i for i in range(290)}
    vocab["."] = 290
    vocab[be[0x80]] = 291
    vocab[_bl("醒")] = 292
    vocab["</think>"] = 293
    vocab["<tool_call>"] = 294
    vocab["</tool_call>"] = 295

    class _Inner:
        all_special_ids = [293, 294, 295]

        def get_vocab(self):
            return vocab

    class _CachedVllmWrapper:
        def __init__(self) -> None:
            self.tokenizer = _Inner()
            self.all_special_ids = [293, 294, 295]

    return _CachedVllmWrapper()


def test_pyproject_declares_vllm_general_plugins_entry_point():
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    eps = data["project"]["entry-points"]["vllm.general_plugins"]
    assert eps["rare_chars_monitor"] == "rare_chars_monitor.vllm_plugin:register"


def test_register_off_adds_zero_meta_path_hooks(monkeypatch):
    reset()
    monkeypatch.setenv("RARE_MONITOR_MODE", "off")
    before = list(sys.meta_path)
    try:
        assert register() is False
        assert list(sys.meta_path) == before
    finally:
        reset()


def test_post_import_patcher_hooks_lazy_vllm_module(tmp_path, monkeypatch):
    reset()
    pkg = tmp_path / "vllm" / "v1" / "engine"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "vllm", tmp_path / "vllm" / "v1", pkg):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "output_processor.py").write_text(
        "class OutputProcessor:\n"
        "    def __init__(self, tokenizer):\n"
        "        self.tokenizer = tokenizer\n"
        "        self.request_states = {}\n"
        "    def add_request(self, req): pass\n"
        "    def process_outputs(self, outs): return outs\n",
        encoding="utf-8",
    )

    saved_mods = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        assert register(config=MonitorConfig(mode="intercept")) is True
        assert any(getattr(f, "target", None) == "vllm.v1.engine.output_processor" for f in sys.meta_path)

        mod = importlib.import_module("vllm.v1.engine.output_processor")
        assert not any(getattr(f, "target", None) == "vllm.v1.engine.output_processor" for f in sys.meta_path)

        proc = mod.OutputProcessor(_fake_vllm_tokenizer())
        ctx = getattr(proc, _CTX_ATTR)
        assert ctx is not None and ctx.service.bundle.vocab_size == 296
        ctx.service.close()
    finally:
        reset()
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)


def test_intercept_reuses_native_stop_string_and_reqs_to_abort():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)
    assert ctx is not None

    async_queue: List[FakeRequestOutput] = []
    proc.add_request(FakeEngineCoreRequest("sync_req"))
    proc.add_request(FakeEngineCoreRequest("async_req", queue=async_queue))
    proc.add_request(FakeEngineCoreRequest("pool_req", pooling=True))

    assert "pool_req" not in ctx.tracked
    assert ctx.tracked == {"sync_req", "async_req"}

    prefix = [i % 200 for i in range(180)] + [293] + [i % 200 for i in range(180)]
    seq_gb = prefix + [292, 290, 1, 2]
    seq_u8 = [1, 2, 3, 291, 4, 5]

    sync_final = None
    aborted_all: List[str] = []
    for i in range(0, len(seq_gb), 2):
        batch = []
        if "sync_req" in proc.request_states:
            batch.append(FakeEngineCoreOutput("sync_req", seq_gb[i : i + 2]))
        if "async_req" in proc.request_states and i < len(seq_u8):
            batch.append(FakeEngineCoreOutput("async_req", seq_u8[i : i + 2]))
        if not batch:
            break
        out = proc.process_outputs(batch)
        aborted_all.extend(out.reqs_to_abort)
        for ro in out.request_outputs:
            if ro.request_id == "sync_req" and ro.finished:
                sync_final = ro

    assert sync_final is not None
    assert sync_final.finish_reason == FinishReason.STOP
    assert sync_final.stop_reason == "rare_chars_monitor: gb>3.85 & letter"
    assert async_queue and async_queue[-1].finished
    assert async_queue[-1].finish_reason == FinishReason.STOP
    assert async_queue[-1].stop_reason == "rare_chars_monitor: bad_utf8"
    assert set(aborted_all) == {"sync_req", "async_req"}
    assert ctx.tracked == set()
    assert ctx.service.counters["intercepts"] == 2
    assert ctx.service.counters["finished"] == 2
    ctx.service.close()


def test_user_stop_string_and_engine_finish_reason_take_precedence():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)

    # 1) EngineCore finishes with LENGTH on the exact triggering bad_utf8 step
    proc.add_request(FakeEngineCoreRequest("r_len"))
    out_len = proc.process_outputs([FakeEngineCoreOutput("r_len", [1, 2, 291], finish_reason=FinishReason.LENGTH)])
    assert out_len.request_outputs[0].finish_reason == FinishReason.LENGTH
    assert out_len.request_outputs[0].stop_reason is None
    assert out_len.reqs_to_abort == []

    # 2) User stop string triggers on the exact same step as bad_utf8
    proc.add_request(FakeEngineCoreRequest("r_user_stop", stop_at_len=3, stop_str="USER_STOP"))
    out_usr = proc.process_outputs([FakeEngineCoreOutput("r_user_stop", [1, 2, 291])])
    assert out_usr.request_outputs[0].finish_reason == FinishReason.STOP
    assert out_usr.request_outputs[0].stop_reason == "USER_STOP"

    assert ctx.service.counters["alerts"] == 2
    assert ctx.service.counters["intercepts"] == 0
    assert ctx.tracked == set()
    ctx.service.close()


def test_lifecycle_cleanup_has_zero_leaks():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)

    proc.add_request(FakeEngineCoreRequest("r_clean"))
    out = proc.process_outputs([FakeEngineCoreOutput("r_clean", [1, 2, 3, 4], finish_reason=FinishReason.STOP)])
    assert out.reqs_to_abort == []
    assert out.request_outputs[0].finish_reason == FinishReason.STOP
    assert out.request_outputs[0].stop_reason is None
    assert ctx.service.counters["alerts"] == 0

    proc.add_request(FakeEngineCoreRequest("parent_0", external_req_id="parent"))
    proc.add_request(FakeEngineCoreRequest("parent_1", external_req_id="parent"))
    assert {"parent_0", "parent_1"} <= ctx.tracked
    aborted = proc.abort_requests(["parent"])
    assert set(aborted) == {"parent_0", "parent_1"}
    assert ctx.tracked == set()
    assert ctx.service.counters["aborted"] == 2

    proc.add_request(FakeEngineCoreRequest("r_err_1"))
    proc.add_request(FakeEngineCoreRequest("r_err_2"))
    proc.propagate_error(RuntimeError("engine died"))
    assert ctx.tracked == set()
    assert ctx.service.counters["aborted"] == 4
    ctx.service.close()


def test_skip_tokenizer_init_fails_open_and_accepts_env_override(tmp_path):
    cls1 = _make_processor_cls()
    install_on_class(cls1, config=MonitorConfig(mode="intercept"))
    proc_none = cls1(tokenizer=None)
    assert getattr(proc_none, _CTX_ATTR) is None
    proc_none.add_request(FakeEngineCoreRequest("r1"))
    out = proc_none.process_outputs([FakeEngineCoreOutput("r1", [1, 2, 3], finish_reason=FinishReason.STOP)])
    assert out.request_outputs[0].finished

    be = _byte_encoder()
    tok_json = tmp_path / "tokenizer.json"
    vocab = {f"Ġw{i}": i for i in range(250)}
    vocab[be[0x80]] = 250
    tok_json.write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab}, "decoder": {"type": "ByteLevel"}, "added_tokens": []}),
        encoding="utf-8",
    )
    cls2 = _make_processor_cls()
    install_on_class(cls2, config=MonitorConfig(mode="intercept", tokenizer=str(tok_json)))
    proc_ov = cls2(tokenizer=None)
    ctx = getattr(proc_ov, _CTX_ATTR)
    assert ctx is not None and ctx.service.bundle.vocab_size == 251
    proc_ov.add_request(FakeEngineCoreRequest("r_ov"))
    out_ov = proc_ov.process_outputs([FakeEngineCoreOutput("r_ov", [1, 2, 250])])
    assert out_ov.request_outputs[0].stop_reason == "rare_chars_monitor: bad_utf8"
    assert out_ov.reqs_to_abort == ["r_ov"]
    ctx.service.close()


@pytest.mark.parametrize("rare_first", [True, False])
def test_coexistence_with_repetition_monitor(rare_first):
    rep_src = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "repetition_monitor", "src")
    )
    if not os.path.isdir(rep_src):
        pytest.skip("sibling repetition_monitor repo not present")
    if rep_src not in sys.path:
        sys.path.insert(0, rep_src)
    from repetition_monitor.config import MonitorConfig as RepMonitorConfig  # type: ignore[import-not-found]
    from repetition_monitor.vllm_plugin import install_on_class as install_rep  # type: ignore[import-not-found]
    from repetition_monitor.vllm_plugin.output_processor import _CTX_ATTR as REP_CTX_ATTR  # type: ignore[import-not-found]

    cls = _make_processor_cls()
    if rare_first:
        install_on_class(cls, config=MonitorConfig(mode="intercept"))
        install_rep(cls, config=RepMonitorConfig(mode="intercept"))
    else:
        install_rep(cls, config=RepMonitorConfig(mode="intercept"))
        install_on_class(cls, config=MonitorConfig(mode="intercept"))

    proc = cls(_fake_vllm_tokenizer())
    rare_ctx = getattr(proc, _CTX_ATTR)
    rep_ctx = getattr(proc, REP_CTX_ATTR)
    assert rare_ctx is not None and rep_ctx is not None

    # 1) Clean request passes both plugins
    proc.add_request(FakeEngineCoreRequest("r_clean"))
    out_c = proc.process_outputs([FakeEngineCoreOutput("r_clean", [1, 2, 3, 4], finish_reason=FinishReason.STOP)])
    assert out_c.request_outputs[0].stop_reason is None

    # 2) Rare-chars bad_utf8 intercepted by rare_chars_monitor
    proc.add_request(FakeEngineCoreRequest("r_rare"))
    out_r = proc.process_outputs([FakeEngineCoreOutput("r_rare", [1, 2, 291])])
    assert out_r.request_outputs[0].stop_reason == "rare_chars_monitor: bad_utf8"
    assert out_r.reqs_to_abort == ["r_rare"]

    # 3) Repetition loop intercepted by repetition_monitor
    loop_seq = np.tile(np.random.default_rng(7).integers(0, 250, size=40), 6).tolist()
    proc.add_request(FakeEngineCoreRequest("r_rep"))
    rep_final = None
    for i in range(0, len(loop_seq), 16):
        out_p = proc.process_outputs([FakeEngineCoreOutput("r_rep", loop_seq[i : i + 16])])
        if out_p.request_outputs and out_p.request_outputs[0].finished:
            rep_final = out_p.request_outputs[0]
            break
    assert rep_final is not None
    assert rep_final.finish_reason == "repetition"
    assert rep_final.stop_reason == "repetition_detected"

    assert rare_ctx.tracked == set() and rep_ctx.tracked == set()
    rare_ctx.service.close()
    rep_ctx.service.close()


def test_lazy_post_import_coexistence_with_repetition_monitor(tmp_path, monkeypatch):
    rep_src = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "repetition_monitor", "src")
    )
    if not os.path.isdir(rep_src):
        pytest.skip("sibling repetition_monitor repo not present")
    if rep_src not in sys.path:
        sys.path.insert(0, rep_src)
    from repetition_monitor.config import MonitorConfig as RepMonitorConfig  # type: ignore[import-not-found]
    from repetition_monitor.vllm_plugin import register as register_rep, reset as reset_rep  # type: ignore[import-not-found]
    from repetition_monitor.vllm_plugin.output_processor import _CTX_ATTR as REP_CTX_ATTR  # type: ignore[import-not-found]

    reset()
    reset_rep()
    pkg = tmp_path / "vllm" / "v1" / "engine"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "vllm", tmp_path / "vllm" / "v1", pkg):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "output_processor.py").write_text(
        "class OutputProcessor:\n"
        "    def __init__(self, tokenizer):\n"
        "        self.tokenizer = tokenizer\n"
        "        self.request_states = {}\n"
        "    def add_request(self, req): pass\n"
        "    def process_outputs(self, outs): return outs\n",
        encoding="utf-8",
    )

    saved_mods = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        assert register_rep(config=RepMonitorConfig(mode="intercept")) is True
        assert register(config=MonitorConfig(mode="intercept")) is True

        mod = importlib.import_module("vllm.v1.engine.output_processor")
        assert not any(getattr(f, "target", None) == "vllm.v1.engine.output_processor" for f in sys.meta_path)

        proc = mod.OutputProcessor(_fake_vllm_tokenizer())
        rare_ctx = getattr(proc, _CTX_ATTR)
        rep_ctx = getattr(proc, REP_CTX_ATTR)
        assert rare_ctx is not None and rep_ctx is not None
        assert rare_ctx.service.bundle.vocab_size == rep_ctx.service.bundle.vocab_size == 296
        rare_ctx.service.close()
        rep_ctx.service.close()
    finally:
        reset()
        reset_rep()
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)

