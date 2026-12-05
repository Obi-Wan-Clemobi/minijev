"""A fake engine for tests: no model, no server. The first answer class of every branch gets P = 0.9, the others share
the rest. Select it with MINIJEV_ENGINE=minijev.fake:load."""

from __future__ import annotations

import torch

from .engine_api import StateCache
from .prompt import LETTERS, NO, YES, render


class _Text:
    """Stands in for the tokenizer: a piece of text is one 'token'."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return [text]


class FakeEngine:
    supports_local = False
    serial = False

    def __init__(self, model: str | None = None):
        self.name = model or "fake"
        self.adapter = self.adapter_sha256 = None
        self.tok = _Text()
        self.state_cache = StateCache(0)
        self.vocab: list[str] = []  # label variants; a "token id" is an index into this list
        self.yes, self.no = self._variants(YES), self._variants(NO)
        self.letters = [self._variants([c]) for c in LETTERS]

    def _variants(self, words: list[str]) -> list[int]:
        ids = []
        for w in words:
            for form in (w, " " + w):
                if form not in self.vocab:
                    self.vocab.append(form)
                ids.append(self.vocab.index(form))
        return sorted(set(ids))

    def prefix_ids(self, state) -> list[str]:
        return [f"STATE:\n{render(state)}\n\n"]

    def suffix_ids(self, block: str) -> list[str]:
        return [block]

    def readouts(self, prefix, branches, mode="packed"):
        rows = torch.full((len(branches), len(self.vocab)), -20.0)
        for r, b in zip(rows, branches):
            k = len(b.classes)
            for n, ids in enumerate(b.classes):
                r[ids] = torch.log(torch.tensor(0.9 if n == 0 else 0.1 / max(k - 1, 1)))
        return rows


def load(model: str | None = None, **kw):
    return FakeEngine(model)
