## 0. Decide

- [ ] 0.1 The user answers the open decisions in `proposal.md`

## 0b. Extract the mechanism (minijev side, branch `tree-module`)

- [x] 0.2 Move `pack`, `pack_tree` and the three readout modes into `src/minijev/tree.py` (torch only); `Engine` calls them
- [x] 0.3 Model-marked tests get their engine through `load_engine` (`poc/tests/conftest.py: make_engine`)
- [ ] 0.4 Run the three model-marked groups once the weights are on this Mac (not run: no weights)

## 1. Move (not started)

- [ ] 1.1 Create `astral-codex/models/` with its own `pyproject.toml` and the same pins
- [x] 1.2a Move `remote.py` to `astral_models/remote.py`; `FakeEngine` made standalone; minijev default is local; `MINIJEV_BACKEND`, `MINIJEV_BASE_URL`, `MINIJEV_PARALLEL` removed (2026-12-04)
- [x] 1.2b `LocalEngine` copied to `astral_models/local.py` (uses `minijev.tree`). Verified on a tiny random-weight Qwen2 model in a scratch HF cache (no download): the model-marked tests give the same pass/fail set as minijev's own `Engine` (22 pass, 4 fail, 1 skipped in both; the 4 fail with random weights on both). Quality tests still need real weights.
- [x] 1.2c (part 1) `Engine(...)` replaced by `load_engine(...)` in `experiments.py`, `train_lora.py`, `state_cache_timing.py`, `sessions/evaluate.py`; type hints use `EngineAPI`, and `LocalEngineAPI` adds model, adapter, adapter_sha256 (minijev session, branch `load-engine`)
- [x] 1.2c (part 2) DROPPED: `Engine` stays in `minijev/engine.py` as the local default, and `from minijev import Engine` stays. Reasons (minijev session, agreed): equivalence on real Hugging Face weights is not shown (the tiny random model leaves 4 tests that fail on both engines); a default of `astral_models` would break `uv run pytest`, the CLI and the quick start without a sibling `PYTHONPATH`. Revisit only with byte-identical logits on real weights, then make `Engine` a thin alias of `LocalEngine`.
- [ ] 1.2d `train_lora.py` and `poc/adapters/`: the recipe reads minijev's frozen splits, so it is an experiment. Recommend it stays in minijev; the user decides. `download_model.py` turns SSL verification off: recommend deleting it, not moving it (the model layer imports `engine_api` and `tree`)
- [ ] 1.3 Point `MINIJEV_ENGINE` at `astral_models:load_engine`; keep `FakeEngine` in minijev
- [ ] 1.4 Run the model-marked tests and one adapter experiment against the moved code
- [ ] 1.5 Update README, the Findings, Weaknesses and Data pages, and the glossary
