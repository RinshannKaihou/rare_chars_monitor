"""Non-intrusive post-import hook finder and idempotent method wrapper utility."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from typing import Any, Callable, Optional


def wrap_class_method(
    target_cls: Any,
    method_name: str,
    wrapper_factory: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> bool:
    """Idempotently wrap `target_cls.<method_name>` once per class."""
    guard = f"_rare_chars_monitor_wrapped_{method_name}"
    if guard in target_cls.__dict__:
        return False
    setattr(target_cls, method_name, wrapper_factory(getattr(target_cls, method_name)))
    setattr(target_cls, guard, True)
    return True


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, original_loader: importlib.abc.Loader, callback: Callable[[Any], None]) -> None:
        self._original_loader = original_loader
        self._callback = callback

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        return self._original_loader.create_module(spec) if hasattr(self._original_loader, "create_module") else None

    def exec_module(self, module: Any) -> None:
        self._original_loader.exec_module(module)
        self._callback(module)


class PostImportPatcher(importlib.abc.MetaPathFinder):
    """One-shot sys.meta_path finder that invokes `callback(module)` right after `target_module` is imported."""

    def __init__(self, target_module: str, callback: Callable[[Any], None]) -> None:
        self.target = target_module
        self._callback = callback
        self.done = False

    def detach(self) -> None:
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> Optional[importlib.machinery.ModuleSpec]:
        if fullname != self.target or self.done:
            return None
        self.done = True
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            self.detach()
            return None
        patched = importlib.machinery.ModuleSpec(
            fullname,
            _PostImportLoader(spec.loader, lambda mod: (self.detach(), self._callback(mod))),
            origin=spec.origin,
            is_package=spec.submodule_search_locations is not None,
        )
        patched.submodule_search_locations = spec.submodule_search_locations
        return patched
