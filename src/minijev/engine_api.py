"""The engine interface. An engine turns a prefix and branches into label log-probs. judge.py and flows.py use only
this module, so they run with any engine: the local transformers Engine, an engine from the model layer (for example LM Studio), or a fake.

Engines are chosen by loader.load_engine (MINIJEV_ENGINE=module:callable).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

MODES = ("naive", "kv", "packed")


@dataclass
class Branch:
    """One path from the end of the state to a readout position."""

    ids: list[int]
    classes: list[list[int]]  # per answer class: the token ids (label variants) it owns
    question: str  # question id this branch belongs to
    pointwise: bool = False  # one of several yes/no branches (a Score level or a Choice option)
    order: list[int] | None = None  # averaged mode: the option index shown at each letter position
    head: tuple[int, ...] = ()  # shared question tokens (two-level tree); sibling branches of a question share it


def groups(branches: list[Branch]) -> list[tuple[tuple[int, ...], list[Branch]]]:
    """Consecutive branches of one question that share a head, as (head, branches); unshared branches alone."""
    out: list = []
    for b in branches:
        if b.head and out and out[-1][0] == b.head and out[-1][1][0].question == b.question:
            out[-1][1].append(b)
        else:
            out.append((b.head, [b]))
    return out


class StateCache:
    """The key/value tensors of recent states, so a repeated state is not prefilled again (Task 4.2, W13).

    Keyed by the prefix token ids. Least recently used entries go first. size 0 turns it off. The stored tensors are
    never changed: the model appends to a copy (torch.cat) and crop() only slices.
    Memory: Qwen2.5-0.5B keeps about 24 KB per token (24 layers x 2 x 2 heads x 64 x 4 bytes), so a 600-token state
    is about 15 MB; Qwen2.5-1.5B keeps about 57 KB per token.
    """

    def __init__(self, size: int = 0):
        self.size, self.entries = size, OrderedDict()
        self.hits = self.misses = self.tokens_saved = 0

    def get(self, key: tuple[int, ...]):
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            self.tokens_saved += len(key)
            return self.entries[key]
        self.misses += 1
        return None

    def put(self, key: tuple[int, ...], layers) -> None:
        self.entries[key] = layers
        self.entries.move_to_end(key)
        while len(self.entries) > self.size:
            self.entries.popitem(last=False)

    def stats(self) -> dict:
        n = self.hits + self.misses
        return {"enabled": self.size > 0, "size": self.size, "entries": len(self.entries), "hits": self.hits,
                "misses": self.misses, "hit_rate": self.hits / n if n else None, "tokens_saved": self.tokens_saved}


class NeedsLocalModel(RuntimeError):
    """A path needs the weights of a local model (generation baselines, LoRA) and the engine has none."""


def require_local(engine, what: str) -> None:
    if not getattr(engine, "supports_local", False):
        raise NeedsLocalModel(f"{what} needs a local model; the engine {engine.name!r} has none")


class EngineAPI(Protocol):
    """What ask() needs from an engine. Token ids are opaque to ask(): they only flow from prefix_ids and
    suffix_ids into readouts, and class_logits indexes the returned rows with Branch.classes."""

    name: str
    yes: list[int]
    no: list[int]
    letters: list[list[int]]
    tok: object  # needs encode(text, add_special_tokens=False) -> list
    state_cache: StateCache
    supports_local: bool
    serial: bool  # true: one request at a time (shared model, context or cache); false: requests may overlap

    def prefix_ids(self, state) -> list: ...

    def suffix_ids(self, block: str) -> list: ...

    def readouts(self, prefix: list, branches: list[Branch], mode: str = "packed"):
        """Log-probs [n_branches, vocab] at the end of every branch."""


class LocalEngineAPI(EngineAPI, Protocol):
    """An engine that holds the weights in this process (supports_local is true). The generation baselines, LoRA
    training and the experiments use these attributes. `model` is a Hugging Face causal LM; `adapter` is the merged
    LoRA directory or None, and `adapter_sha256` is the hash of its weights."""

    model: object
    adapter: str | None
    adapter_sha256: str | None
