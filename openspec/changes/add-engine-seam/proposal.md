## Why

`ask()` already takes an engine as an argument, but `engine.py` holds both the readout mechanism and the model plumbing
(weights, LoRA), and `judge.py` imports it. Any other engine, such as an OpenAI-style server, cannot plug in. The
workflow runner in astral-codex needs minijev to read labels from LM Studio (`qwen3-coder-30b`) with no local weights.

## What Changes

- **Engine interface**: `engine_api.py` holds `Branch`, `groups`, `StateCache`, `MODES` and the `EngineAPI` protocol.
  `engine.py` re-exports them, so old imports work.
- **Engine entry point**: `MINIJEV_ENGINE=module:callable` chooses the engine (`loader.py`). The default keeps the
  `MINIJEV_BACKEND` switch (`local` or `remote`).
- **Remote engine** (moved to `astral-codex/models/` on 2026-12-04, change `split-model-layer`): it reads label log-probs from `/chat/completions` (top 20 logprobs, `max_tokens=1`).
- **Local-only guard**: engines have `supports_local`. Generation, `/v1/tree`, `/v1/compare` and `/v1/same_format`
  return 501 for an engine without weights.
- **Fake engine**: `fake.py` runs `ask()` with no model, for tests.
- `minijev.Engine` loads lazily.

Built before this change was written (2026-12-04, branch `engine-seam`). This file records it.

## Capabilities

### New Capabilities
- `engine-interface`: what `ask()` needs from an engine, and how an engine is chosen.

### Modified Capabilities

## Impact

- `src/minijev/{engine,engine_api,loader,remote,fake,generation,judge,settings,cli,__init__}.py`,
  `src/minijev/api/server.py`, `poc/tests/test_seam.py`, `poc/minijev.lmstudio.env`, `README.md`.
- The shipped `poc/minijev.env` stays on local weights (decided by the user, 2026-12-04: LM Studio as a shipped default
  is not needed). `poc/minijev.lmstudio.env` holds the LM Studio settings; start with `MINIJEV_ENV_FILE`.
