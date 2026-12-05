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
    """The model and the attn and threads dials come from the settings unless the caller gives them."""
    s = Settings.load()
    module, _, attr = s.engine.partition(":")
    assert module and attr, f"MINIJEV_ENGINE must be module:callable, not {s.engine!r}"
    return getattr(importlib.import_module(module), attr)(model or s.model, **{"attn": s.attn, "threads": s.threads, **kw})
