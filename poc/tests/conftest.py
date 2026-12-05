"""Shared test helpers."""

import os


def make_engine(model: str, **kw):
    """The engine for a model-marked test, through load_engine (MINIJEV_ENGINE picks the implementation).

    The default is local weights whatever minijev.env says: the environment variable beats the file."""
    from minijev.loader import load_engine
    return load_engine(model, **kw)


def tol(engine, strict: float = 1e-3) -> float:
    """The logit tolerance of an engine: strict for a float32 CPU engine. An engine on another runtime (llama.cpp on Metal
    float16, a remote server) sets `logit_tolerance` to its measured noise."""
    return getattr(engine, "logit_tolerance", strict)


def need_local(engine, what: str) -> None:
    """Skip a test that needs the weights of a local model (generation, the tree view, LoRA)."""
    import pytest
    if not getattr(engine, "supports_local", False):
        pytest.skip(f"{what} needs a local model")


def need_capability(engine, flag: str, what: str) -> None:
    """Skip a test of something an engine does not do. Flags default to True: has_state_cache (reuses a prefix across
    calls), token_ids (its ids are real tokens, so a shared question head saves tokens)."""
    import pytest
    if not getattr(engine, flag, True):
        pytest.skip(f"this engine has no {what}")
