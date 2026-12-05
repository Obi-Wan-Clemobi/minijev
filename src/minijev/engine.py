"""The model, and the three ways to evaluate a prefix tree: naive, kv and packed."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from . import tree
from .engine_api import MODES, Branch, StateCache, groups  # noqa: F401  (re-exported: the old import path)
from .prompt import LETTERS, NO, SYSTEM, YES, render
from .settings import Settings

class Engine:
    supports_local = True  # has .model and .tok: the generation baselines and LoRA work
    serial = True  # one forward pass at a time

    def __init__(self, model: str | None = None, attn: str | None = None, threads: int | None = None,
                 adapter: str | None = None):
        """adapter: a LoRA directory (poc/train_lora.py). It is merged into the weights, so every mode runs as before.
        Needs peft (uv group "train")."""
        s = Settings.load() if None in (model, attn, threads) else Settings()
        model, attn, threads = model or s.model, attn or s.attn, threads or s.threads
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=torch.float32, attn_implementation=attn
        ).eval()
        self.name = model
        self.adapter = self.adapter_sha256 = None
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
            weights = next(p for p in (Path(adapter) / "adapter_model.safetensors", Path(adapter) / "adapter_model.bin")
                           if p.exists())
            self.adapter, self.adapter_sha256 = str(adapter), hashlib.sha256(weights.read_bytes()).hexdigest()
        self.state_cache = StateCache(0)  # off; the server sets the size from MINIJEV_STATE_CACHE
        self.yes = self._variants(YES)
        self.no = self._variants(NO)
        self.letters = [self._variants([c]) for c in LETTERS]
        sentinel = "\x00SPLIT\x00"
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": sentinel}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self._head, self._tail = text.split(sentinel)

    def _variants(self, words: list[str]) -> list[int]:
        """Token ids for each word with and without a leading space. Each must be one token."""
        ids = []
        for w in words:
            for form in (w, " " + w):
                t = self.tok.encode(form, add_special_tokens=False)
                assert len(t) == 1, f"label {form!r} is {len(t)} tokens"
                ids.append(t[0])
        return sorted(set(ids))

    # ---- prompt pieces: tokenized separately, never as one joined string ----
    def prefix_ids(self, state) -> list[int]:
        text = f"{self._head}STATE:\n{render(state)}\n\n"
        return self.tok.encode(text, add_special_tokens=False)

    def suffix_ids(self, block: str) -> list[int]:
        return self.tok.encode(block + self._tail, add_special_tokens=False)

    # ---- the three ways to evaluate a prefix tree ----
    def readouts(self, prefix: list[int], branches: list[Branch], mode: str = "packed") -> torch.Tensor:
        """Next-token log-probs (full vocab) at the last token of every branch: [n_branches, vocab]."""
        return tree.readouts(self.model, prefix, branches, mode, self.prefilled, bool(self.state_cache.size))

    def prefilled(self, prefix: list[int]) -> DynamicCache:
        """A cache that holds the state's keys and values: from the state cache when it has them, else computed."""
        key = tuple(prefix)
        layers = self.state_cache.get(key) if self.state_cache.size else None
        if layers is not None:
            return DynamicCache.from_legacy_cache(layers)
        cache = DynamicCache()
        self.model(torch.tensor([prefix]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        if self.state_cache.size:
            self.state_cache.put(key, cache.to_legacy_cache())
        return cache

    def pack_tree(self, n_prefix: int, tree_lengths: list[tuple[int, list[int]]]):
        return tree.pack_tree(n_prefix, tree_lengths)

    def pack(self, n_prefix: int, lengths: list[int]):
        return tree.pack(n_prefix, lengths)
