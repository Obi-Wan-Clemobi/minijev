"""Shared test helpers."""

import os


def make_engine(model: str, **kw):
    """The engine for a model-marked test, through load_engine (MINIJEV_ENGINE picks the implementation).

    The default is local weights whatever minijev.env says: the environment variable beats the file."""
    from minijev.loader import load_engine
    return load_engine(model, **kw)
