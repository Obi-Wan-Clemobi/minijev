"""A readout through an OpenAI-style chat server (LM Studio), not a local model.

RemoteEngine has the same interface as Engine for ask(): prefix_ids, suffix_ids, readouts, yes, no, letters, name.
It sends one chat request per branch with max_tokens=1 and logprobs, and reads the label probabilities from the
top logprobs. The server tokenizes and applies the chat template, so the "ids" here are text pieces.

Limits (Measured on LM Studio, 2026-12-04): the server returns the top 20 tokens only, so a label outside the top
20 gets a floor value just below the 20th. The packed and kv modes do not exist here: every mode sends the same
requests. The server keeps its own prompt cache, so a repeated state is cheap. The generation baselines (Compare
page) and LoRA adapters need a local model and are not supported.
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch

from .engine import Branch, StateCache
from .prompt import LETTERS, NO, SYSTEM, YES, render
from .settings import Settings

TOP = 20


class _Text:
    """Stands in for the tokenizer: a piece of text is one 'token', so lists of pieces join into the prompt."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return [text]


class RemoteEngine:
    def __init__(self, model: str | None = None, base_url: str | None = None, parallel: int | None = None):
        s = Settings.load()
        self.name = model or s.model
        self.base_url = (base_url or s.base_url).rstrip("/")
        self.parallel = parallel or s.parallel
        self.adapter = self.adapter_sha256 = None
        self.tok = _Text()
        self.state_cache = StateCache(0)  # unused: the server caches the prompt prefix
        self.vocab: list[str] = []  # the label variants; a "token id" is an index into this list
        self.yes = self._variants(YES)
        self.no = self._variants(NO)
        self.letters = [self._variants([c]) for c in LETTERS]
        self._index = {t: i for i, t in enumerate(self.vocab)}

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

    def _one(self, text: str) -> list[float]:
        body = {"model": self.name, "messages": [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": text}],
                "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
        req = urllib.request.Request(f"{self.base_url}/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            top = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        floor = min(t["logprob"] for t in top) - 1.0  # a token outside the top 20 is below the 20th
        row = [floor] * len(self.vocab)
        for t in top:
            i = self._index.get(t["token"])
            if i is not None:
                row[i] = max(row[i], t["logprob"])  # variants never repeat in one response
        return row

    def readouts(self, prefix: list[str], branches: list[Branch], mode: str = "packed") -> torch.Tensor:
        """Log-probs over the label vocabulary at the end of every branch: [n_branches, len(vocab)]."""
        texts = ["".join(prefix) + "".join(b.head) + "".join(b.ids) for b in branches]
        with ThreadPoolExecutor(self.parallel) as pool:
            rows = list(pool.map(self._one, texts))
        return torch.tensor(rows, dtype=torch.float32)


def load_engine(model: str | None = None, **kw):
    """Engine() for backend=local, RemoteEngine() for backend=remote (MINIJEV_BACKEND in minijev.env)."""
    s = Settings.load()
    if s.backend == "remote":
        return RemoteEngine(model)
    from .engine import Engine
    return Engine(model, **kw)
