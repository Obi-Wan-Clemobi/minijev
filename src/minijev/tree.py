"""Pack and read out a prefix tree. Torch only: no transformers import.

The model is any callable with the Hugging Face causal-LM call signature. The caller supplies `prefilled`,
which returns a cache of the state (it needs the transformers cache class, so it stays with the engine).
"""

from __future__ import annotations

from typing import Callable

import torch

from .engine_api import Branch, groups


def pack_tree(n_prefix: int, tree: list[tuple[int, list[int]]]):
    """Position ids, additive 4D mask and readout indices for [prefix][head1][b1a][b1b]...[head2][b2a]...

    tree: per group, (length of its shared head, lengths of its branches); a head of length 0 means no sharing.
    Token i may attend to token j iff j <= i and (j is in the prefix, or in i's own node, or in the head that is
    the parent of i's branch). A head's positions start at n_prefix; its branches' positions continue after it.
    """
    total = n_prefix + sum(h + sum(ls) for h, ls in tree)
    segment = torch.zeros(total, dtype=torch.long)  # 0 = prefix; every head and branch has its own id
    parent = [0]  # parent[node id] = the node it may also see (0 = the prefix only)
    pos = torch.arange(total)
    last, start = [], n_prefix
    for h, lengths in tree:
        head_id = 0
        if h:
            head_id = len(parent)
            parent.append(0)
            segment[start : start + h] = head_id
            pos[start : start + h] = torch.arange(n_prefix, n_prefix + h)
            start += h
        for n in lengths:
            node = len(parent)
            parent.append(head_id)
            segment[start : start + n] = node
            pos[start : start + n] = torch.arange(n_prefix + h, n_prefix + h + n)
            last.append(start + n - 1)
            start += n
    par = torch.tensor(parent)[segment]
    causal = torch.ones(total, total, dtype=torch.bool).tril()
    visible = causal & ((segment[None, :] == 0) | (segment[None, :] == segment[:, None]) | (segment[None, :] == par[:, None]))
    mask = torch.zeros(total, total, dtype=torch.float32)
    mask.masked_fill_(~visible, torch.finfo(torch.float32).min)
    return pos[None, :], mask[None, None], torch.tensor(last)


def pack(n_prefix: int, lengths: list[int]):
    """Position ids, additive 4D mask and readout indices for [prefix][b1][b2]...

    Token i may attend to token j iff j <= i and (j is in the prefix, or i and j are in
    the same branch). Positions restart at n_prefix in every branch, so the largest
    position is n_prefix + longest branch: Jev's "state plus the longest question".
    """
    total = n_prefix + sum(lengths)
    segment = torch.zeros(total, dtype=torch.long)  # 0 = prefix, k = branch k
    pos = torch.arange(total)
    last, start = [], n_prefix
    for k, n in enumerate(lengths, start=1):
        segment[start : start + n] = k
        pos[start : start + n] = torch.arange(n_prefix, n_prefix + n)
        last.append(start + n - 1)
        start += n
    causal = torch.ones(total, total, dtype=torch.bool).tril()
    visible = causal & ((segment[None, :] == 0) | (segment[None, :] == segment[:, None]))
    mask = torch.zeros(total, total, dtype=torch.float32)
    mask.masked_fill_(~visible, torch.finfo(torch.float32).min)
    return pos[None, :], mask[None, None], torch.tensor(last)


@torch.inference_mode()
def readouts(model, prefix: list[int], branches: list[Branch], mode: str, prefilled: Callable,
             state_cached: bool = False) -> torch.Tensor:
    """Next-token log-probs (full vocab) at the last token of every branch: [n_branches, vocab].

    prefilled(prefix): a cache that holds the state's keys and values.
    state_cached: if true, the packed mode runs only the tree on top of that cache.
    """
    if mode == "naive":
        rows = [model(torch.tensor([prefix + list(b.head) + b.ids]), logits_to_keep=1).logits[0, -1]
                for b in branches]
    elif mode == "kv":
        cache = prefilled(prefix)
        rows = []
        for head, group in groups(branches):
            if head:  # the shared question: once, then every level on top of it
                model(torch.tensor([list(head)]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            for b in group:
                out = model(torch.tensor([b.ids]), past_key_values=cache, use_cache=True, logits_to_keep=1)
                rows.append(out.logits[0, -1])
                cache.crop(len(prefix) + len(head))  # back to state (+ question) for the next branch
            cache.crop(len(prefix))
    elif mode == "packed":
        tree = groups(branches)
        pos, mask, last = pack_tree(len(prefix), [(len(h), [len(b.ids) for b in g]) for h, g in tree])
        tokens = prefix + [t for h, g in tree for t in list(h) + [t for b in g for t in b.ids]]
        if state_cached:  # the state from the cache (or prefilled once and stored); the tree on top
            n = len(prefix)
            out = model(torch.tensor([tokens[n:]]), past_key_values=prefilled(prefix), use_cache=True,
                        attention_mask=mask[:, :, n:, :], position_ids=pos[:, n:], logits_to_keep=last - n)
        else:
            out = model(torch.tensor([tokens]), attention_mask=mask, position_ids=pos, logits_to_keep=last)
        rows = list(out.logits[0])
    else:
        raise ValueError(mode)
    return torch.log_softmax(torch.stack(rows).float(), dim=-1)
