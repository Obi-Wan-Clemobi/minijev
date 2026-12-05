## Why

astral-codex owns model storage (`~/AI-Models`), model names (`config.yaml`) and serving (LM Studio, Ollama). minijev
holds the weight loading, LoRA training and adapters beside its readout logic. The user wants the model layer in
astral-codex and the surrounding logic to stay in minijev.

**Status: done 2026-12-04 (see tasks.md). The model layer lives in `astral-codex/models/`; `Engine` stays in minijev as the local default.**

## What Changes (proposed)

- Move to `astral-codex/models/` (a separate uv project): the weight-loading half of `Engine`, `remote.py`,
  `train_lora.py`, `download_model.py`, `poc/adapters/`.
- Stay in minijev: `pack_tree`, `readouts`, prompts, calibration, flows, the web app, experiments, `FakeEngine`.
- minijev loads the engine with `MINIJEV_ENGINE=astral_models:load_engine` and a uv path source.
- Requires `add-engine-seam`.

## Decisions (user, 2026-12-04)

1. The adapter experiments (E20 to E22) stay in minijev and get their engine through the loader. Accepted.
2. minijev's research core MAY depend on the model package, through `MINIJEV_ENGINE` only. Accepted.
3. The `torch==2.2.2` and Python 3.12 pins stay. Accepted (the user does not expect them to matter).
4. The shipped `poc/minijev.env` stays on local weights; LM Studio settings go in `poc/minijev.lmstudio.env`. Accepted.
5. The sessions share the work: the minijev session owns the minijev side (this change, docs, experiments, pages,
   tests); the astral-codex session owns `astral-codex/models/`. Merge branches before any move.

## Risks (Inferred, from the minijev session)

- Untracked `poc/adapters/` and the model-marked tests depend on the local weights path.
- The glossary terms (packed, readout, branch) tie to engine internals.
- The Findings, Weaknesses and Data pages must stay current with any move.

## Capabilities

### New Capabilities
- `model-layer`: where weights, adapters and training live.

### Modified Capabilities
- `engine-interface` (from `add-engine-seam`).

## Impact

- minijev: `engine.py`, `remote.py`, `train_lora.py`, `download_model.py`, `poc/adapters/`, `pyproject.toml`, tests, docs.
- astral-codex: a new `models/` project. See `docs/minijev-model-split.md` there.
