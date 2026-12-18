"""vLLM general plugin entry point (`vllm.general_plugins`)."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from ..config import MonitorConfig, load_env_config
from .output_processor import install_on_class, install_on_module
from .patcher import PostImportPatcher

log = logging.getLogger("rare_chars_monitor")

TARGET_MODULE = "vllm.v1.engine.output_processor"

_registered = False
_active_finder: Optional[PostImportPatcher] = None


def register(config: Optional[MonitorConfig] = None) -> bool:
    """Entry point declared under `[project.entry-points."vllm.general_plugins"]`."""
    global _registered, _active_finder
    if _registered:
        return True

    cfg = load_env_config() if config is None else config
    if not cfg.enabled:
        log.debug("[rare_chars_monitor] RARE_MONITOR_MODE=off; vLLM plugin skipped")
        return False

    _registered = True
    mod = sys.modules.get(TARGET_MODULE)
    if mod is not None:
        install_on_module(mod, config=cfg)
    else:
        finder = PostImportPatcher(TARGET_MODULE, lambda m: install_on_module(m, config=cfg))
        _active_finder = finder
        sys.meta_path.insert(0, finder)
        log.debug("[rare_chars_monitor] registered PostImportPatcher for %s", TARGET_MODULE)
    return True


def reset() -> None:
    """Reset plugin registration state and detach any pending meta_path finder (for tests)."""
    global _registered, _active_finder
    _registered = False
    if _active_finder is not None:
        _active_finder.detach()
        _active_finder = None


__all__ = ["TARGET_MODULE", "install_on_class", "install_on_module", "register", "reset"]
