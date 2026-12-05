"""A fake engine for tests: no model, no server. The first answer class of every branch gets P = 0.9, the others share
the rest. Select it with MINIJEV_ENGINE=minijev.fake:load."""

from __future__ import annotations

import torch

from .remote import RemoteEngine


class FakeEngine(RemoteEngine):
    def __init__(self, model: str | None = None):
        super().__init__(model or "fake")
        self.name = model or "fake"

    def readouts(self, prefix, branches, mode="packed"):
        rows = torch.full((len(branches), len(self.vocab)), -20.0)
        for r, b in zip(rows, branches):
            k = len(b.classes)
            for n, ids in enumerate(b.classes):
                r[ids] = torch.log(torch.tensor(0.9 if n == 0 else 0.1 / max(k - 1, 1)))
        return rows


def load(model: str | None = None, **kw):
    return FakeEngine(model)
