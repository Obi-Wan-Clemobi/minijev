"""Choose an engine. MINIJEV_ENGINE=module:callable names a function that takes (model=None, **kw) and returns an
engine (see engine_api.EngineAPI). The default is the local transformers Engine. Other engines, such as the LM Studio
engine, come from the astral-codex model layer: MINIJEV_ENGINE=astral_models:load_engine."""

from __future__ import annotations

import importlib

from .settings import Settings


def default_engine(model: str | None = None, **kw):
    from .engine import Engine
    return Engine(model, **kw)


def load_engine(model: str | None = None, **kw):
    module, _, attr = Settings.load().engine.partition(":")
    assert module and attr, f"MINIJEV_ENGINE must be module:callable, not {Settings.load().engine!r}"
    return getattr(importlib.import_module(module), attr)(model, **kw)
