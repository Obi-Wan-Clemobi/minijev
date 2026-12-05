## Context

A local engine in `astral-codex/models/` needs `pack_tree`, `pack` and the packed, kv and naive readout logic. These
sat inside `Engine`. The first spec allowed the model layer to import only `engine_api`.

## Decision

Move the mechanism out of the class into `src/minijev/tree.py`. The module is torch only. The model layer MAY
import `minijev.engine_api` and `minijev.tree`.

- `tree.readouts(model, prefix, branches, mode, prefilled, state_cached)` takes the model as a callable with the
  Hugging Face causal-LM signature.
- `prefilled` stays with the engine, because it needs the transformers cache class. The engine passes it in.
- `Engine.readouts`, `Engine.pack` and `Engine.pack_tree` stay as thin wrappers: the same behavior and the same
  names for existing callers.

## Rejected

- Copy the mechanism into the model layer. Two copies of the mask logic can drift, and the logic is the core result.
