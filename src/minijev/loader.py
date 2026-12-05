"""Choose an engine. MINIJEV_ENGINE=module:callable names a function that takes (model=None, **kw) and returns an
engine (see engine_api.EngineAPI). The default switches on MINIJEV_BACKEND: local weights or a remote server."""

from __future__ import annotations

import importlib

from .settings import Settings


def default_engine(model: str | None = None, **kw):
    if Settings.load().backend == "remote":
        from .remote import RemoteEngine
        return RemoteEngine(model)
    from .engine import Engine
    return Engine(model, **kw)


def load_engine(model: str | None = None, **kw):
    module, _, attr = Settings.load().engine.partition(":")
    assert module and attr, f"MINIJEV_ENGINE must be module:callable, not {Settings.load().engine!r}"
    return getattr(importlib.import_module(module), attr)(model, **kw)
