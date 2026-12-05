## Why

astral-codex owns model storage (`~/AI-Models`), model names (`config.yaml`) and serving (LM Studio, Ollama). minijev
holds the weight loading, LoRA training and adapters beside its readout logic. The user wants the model layer in
astral-codex and the surrounding logic to stay in minijev.

**Status: proposal only. No code is moved. It needs the user's approval (the user decides; a peer session cannot).**

## What Changes (proposed)

- Move to `astral-codex/models/` (a separate uv project): the weight-loading half of `Engine`, `remote.py`,
  `train_lora.py`, `download_model.py`, `poc/adapters/`.
- Stay in minijev: `pack_tree`, `readouts`, prompts, calibration, flows, the web app, experiments, `FakeEngine`.
- minijev loads the engine with `MINIJEV_ENGINE=astral_models:load_engine` and a uv path source.
- Requires `add-engine-seam`.

## Open decisions

1. Do the adapter experiments (E20 to E22) stay in minijev and import the engine through the loader?
2. Packed mode needs a local forward pass. May minijev's research core then depend on the model package?
3. Keep the `torch==2.2.2` and Python 3.12 pins?
4. Is the shipped `poc/minijev.env` pointed at LM Studio, or at local weights?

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
