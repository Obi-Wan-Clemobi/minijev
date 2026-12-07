"""The synchronous library call for a calling project: no HTTP, no server, no debug output.

    from minijev.step import decide
    out = decide("Payouts failed for 3 days.", {"urgent": {"type": "noul", "instructions": "Is this urgent?"}},
                 unsure_below=0.3)
    out["answers"]["urgent"]["label"]   # "yes", "no" or "unsure"

It returns the frozen response of ask(minimal=True). The input stays in the process.
"""

from __future__ import annotations

from .judge import ask
from .settings import Settings


def decide(state, questions: dict, *, engine=None, unsure_below: float | None = None, logprobs: bool = False,
           settings: Settings | None = None, mode: str = "packed") -> dict:
    """Answer the questions about the state in one pass. engine=None loads the engine that MINIJEV_ENGINE names."""
    if engine is None:
        from .loader import load_engine
        engine = load_engine()
    return ask(engine, {"state": state, "questions": questions}, mode, settings=settings, minimal=True,
               unsure_below=unsure_below, logprobs=logprobs)
