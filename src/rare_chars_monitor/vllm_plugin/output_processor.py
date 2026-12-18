"""Runtime lifecycle hooks on vLLM V1 OutputProcessor and per-request IncrementalDetokenizer."""

from __future__ import annotations

from functools import wraps
import logging
from typing import Any, Callable, Dict, Optional, Set

from ..config import MonitorConfig, load_env_config
from ..serving.service import MonitorService
from .patcher import wrap_class_method

log = logging.getLogger("rare_chars_monitor")
_CTX_ATTR = "_rare_chars_monitor_ctx"


class _ProcessorContext:
    __slots__ = ("service", "tracked", "core_finished", "intercepted_in_step")

    def __init__(self, service: MonitorService) -> None:
        self.service = service
        self.tracked: Set[str] = set()
        self.core_finished: Set[str] = set()
        self.intercepted_in_step: Set[str] = set()


class _DetokenizerHookProxy:
    """Transparent __slots__-safe proxy around a request's IncrementalDetokenizer."""

    __slots__ = ("_inner", "_ctx", "_req_id")

    def __init__(self, inner: Any, ctx: _ProcessorContext, req_id: str) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_ctx", ctx)
        object.__setattr__(self, "_req_id", req_id)

    def update(self, new_token_ids: Any, stop_terminated: bool) -> Optional[str]:
        orig_stop = self._inner.update(new_token_ids, stop_terminated)
        ctx = self._ctx
        can_intercept = (not orig_stop) and (not stop_terminated) and (self._req_id not in ctx.core_finished)
        rare_stop = ctx.service.feed(self._req_id, new_token_ids, can_intercept=can_intercept) if new_token_ids else None
        if orig_stop:
            return orig_stop
        if can_intercept and rare_stop is not None:
            ctx.intercepted_in_step.add(self._req_id)
            return rare_stop
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._inner, name, value)


def _attach_request(processor: Any, ctx: _ProcessorContext, rid: str) -> None:
    req_states = getattr(processor, "request_states", None)
    req_state = req_states.get(rid) if isinstance(req_states, dict) else None
    detok = getattr(req_state, "detokenizer", None) if req_state is not None else None
    if detok is None or isinstance(detok, _DetokenizerHookProxy):
        return
    req_state.detokenizer = _DetokenizerHookProxy(detok, ctx, rid)
    ctx.service.register(rid)
    ctx.tracked.add(rid)


def _make_init_wrapper(config_provider: Callable[[], MonitorConfig]):
    def _factory(orig_init: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(orig_init)
        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            setattr(self, _CTX_ATTR, None)
            try:
                cfg = config_provider()
                if not cfg.enabled:
                    return
                target = cfg.tokenizer if cfg.tokenizer is not None else getattr(self, "tokenizer", None)
                if target is None:
                    log.warning(
                        "[rare_chars_monitor] OutputProcessor.tokenizer is None and RARE_MONITOR_TOKENIZER is unset; disabled."
                    )
                    return
                setattr(self, _CTX_ATTR, _ProcessorContext(MonitorService(cfg, target)))
            except Exception as exc:
                log.warning("[rare_chars_monitor] failed to initialize MonitorService: %s", exc, exc_info=True)

        return _wrapped_init

    return _factory


def _make_add_request_wrapper(orig_add_request: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(orig_add_request)
    def _wrapped_add_request(self: Any, *args: Any, **kwargs: Any) -> Any:
        res = orig_add_request(self, *args, **kwargs)
        ctx: Optional[_ProcessorContext] = getattr(self, _CTX_ATTR, None)
        if ctx is not None:
            req = args[0] if args else kwargs.get("request")
            rid = getattr(req, "request_id", req if isinstance(req, str) else kwargs.get("request_id"))
            if rid is not None:
                _attach_request(self, ctx, str(rid))
        return res

    return _wrapped_add_request


def _make_process_outputs_wrapper(orig_process_outputs: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(orig_process_outputs)
    def _wrapped_process_outputs(self: Any, engine_core_outputs: Any, *args: Any, **kwargs: Any) -> Any:
        ctx: Optional[_ProcessorContext] = getattr(self, _CTX_ATTR, None)
        if ctx is None or not engine_core_outputs:
            return orig_process_outputs(self, engine_core_outputs, *args, **kwargs)

        core_finished: Dict[str, Any] = {}
        batch_tracked = []
        for eco in engine_core_outputs:
            rid = getattr(eco, "request_id", None)
            if rid is not None:
                fr = getattr(eco, "finish_reason", None)
                if fr is not None:
                    core_finished[rid] = fr
                if rid in ctx.tracked:
                    batch_tracked.append(rid)

        ctx.core_finished = set(core_finished)
        ctx.intercepted_in_step.clear()
        try:
            result = orig_process_outputs(self, engine_core_outputs, *args, **kwargs)
        finally:
            ctx.core_finished = set()

        if batch_tracked:
            req_states = getattr(self, "request_states", {})
            for rid in batch_tracked:
                if rid not in req_states and rid in ctx.tracked:
                    ctx.tracked.discard(rid)
                    reason_str = (
                        "stop"
                        if (rid in ctx.intercepted_in_step or rid not in core_finished)
                        else str(core_finished[rid])
                    )
                    ctx.service.finish(rid, reason_str)
        ctx.intercepted_in_step.clear()
        return result

    return _wrapped_process_outputs


def _make_abort_requests_wrapper(orig_abort_requests: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(orig_abort_requests)
    def _wrapped_abort_requests(self: Any, request_ids: Any, *args: Any, **kwargs: Any) -> Any:
        ctx: Optional[_ProcessorContext] = getattr(self, _CTX_ATTR, None)
        if ctx is None:
            return orig_abort_requests(self, request_ids, *args, **kwargs)
        res = orig_abort_requests(self, request_ids, *args, **kwargs)
        req_states = getattr(self, "request_states", None)
        gone = (ctx.tracked - req_states.keys()) if isinstance(req_states, dict) else (set(res or request_ids) & ctx.tracked)
        for rid in list(gone):
            ctx.tracked.discard(rid)
            ctx.service.abort(rid)
        return res

    return _wrapped_abort_requests


def _make_propagate_error_wrapper(orig_propagate_error: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(orig_propagate_error)
    def _wrapped_propagate_error(self: Any, *args: Any, **kwargs: Any) -> Any:
        ctx: Optional[_ProcessorContext] = getattr(self, _CTX_ATTR, None)
        if ctx is not None:
            for rid in list(ctx.tracked):
                ctx.tracked.discard(rid)
                ctx.service.abort(rid)
        return orig_propagate_error(self, *args, **kwargs)

    return _wrapped_propagate_error


def install_on_class(output_processor_cls: Any, config: Optional[MonitorConfig] = None) -> bool:
    """Attach runtime hooks directly onto an OutputProcessor class (idempotent per class)."""
    provider = (lambda: config) if config is not None else load_env_config
    if not wrap_class_method(output_processor_cls, "__init__", _make_init_wrapper(provider)):
        return False
    wrap_class_method(output_processor_cls, "add_request", _make_add_request_wrapper)
    wrap_class_method(output_processor_cls, "process_outputs", _make_process_outputs_wrapper)
    if hasattr(output_processor_cls, "abort_requests"):
        wrap_class_method(output_processor_cls, "abort_requests", _make_abort_requests_wrapper)
    if hasattr(output_processor_cls, "propagate_error"):
        wrap_class_method(output_processor_cls, "propagate_error", _make_propagate_error_wrapper)
    log.info(
        "[rare_chars_monitor] runtime hooks installed on %s.%s",
        output_processor_cls.__module__,
        output_processor_cls.__name__,
    )
    return True


def install_on_module(module: Any, config: Optional[MonitorConfig] = None) -> bool:
    cls = getattr(module, "OutputProcessor", None)
    if cls is None:
        log.warning(
            "[rare_chars_monitor] OutputProcessor not found in %s; hooks skipped",
            getattr(module, "__name__", module),
        )
        return False
    return install_on_class(cls, config=config)
