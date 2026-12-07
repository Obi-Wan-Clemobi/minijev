## 0. Decide

- [x] 0.1 Decided (the user, 2026-12-04): see `proposal.md`. The user then delegated every further decision to the astral-codex session: decide for the desired outcome

## 0b. Extract the mechanism (minijev side, branch `tree-module`)

- [x] 0.2 Move `pack`, `pack_tree` and the three readout modes into `src/minijev/tree.py` (torch only); `Engine` calls them
- [x] 0.3 Model-marked tests get their engine through `load_engine` (`poc/tests/conftest.py: make_engine`)
- [x] 0.4 Model-marked tests on real weights (2026-12-06/07): 27 of 27 pass on Qwen2.5-1.5B through `Engine` and through `LocalEngine` (24 of 27 on 0.5B; the 3 template tests need 1.5B). The logits of the two engines are identical (maximum difference 0.0) in all three modes on 0.5B and on 1.5B

## 1. Move (not started)

- [x] 1.1 `astral-codex/models/` with its own `pyproject.toml` and the same pins; extras `local` and `gguf`
- [x] 1.2a Move `remote.py` to `astral_models/remote.py`; `FakeEngine` made standalone; minijev default is local; `MINIJEV_BACKEND`, `MINIJEV_BASE_URL`, `MINIJEV_PARALLEL` removed (2026-12-04)
- [x] 1.2b `LocalEngine` copied to `astral_models/local.py` (uses `minijev.tree`). Verified on a tiny random-weight Qwen2 model in a scratch HF cache (no download): the model-marked tests give the same pass/fail set as minijev's own `Engine` (22 pass, 4 fail, 1 skipped in both; the 4 fail with random weights on both). Quality tests still need real weights.
- [x] 1.2c (part 1) `Engine(...)` replaced by `load_engine(...)` in `experiments.py`, `train_lora.py`, `state_cache_timing.py`, `sessions/evaluate.py`; type hints use `EngineAPI`, and `LocalEngineAPI` adds model, adapter, adapter_sha256 (minijev session, branch `load-engine`)
- [x] 1.2c (part 2) DROPPED: `Engine` stays in `minijev/engine.py` as the local default, and `from minijev import Engine` stays. Reasons (minijev session, agreed): equivalence on real Hugging Face weights is not shown (the tiny random model leaves 4 tests that fail on both engines); a default of `astral_models` would break `uv run pytest`, the CLI and the quick start without a sibling `PYTHONPATH`. Revisit only with byte-identical logits on real weights, then make `Engine` a thin alias of `LocalEngine`.
- [x] 1.2d Decided: `train_lora.py` and `poc/adapters/` STAY in minijev (the recipe reads minijev's frozen splits, so it is an experiment; it gets its engine through `load_engine`). `download_model.py`, `run_experiments_no_ssl.py` and `start_with_no_ssl.py` DELETED: they turned certificate checks off for every download. `MINIJEV_INSECURE_SSL=1` stays as the explicit, warned opt-in
- [x] 1.2e The llama.cpp engine (`astral_models/llama.py`) runs the existing GGUF with all three modes (not in the original plan; added so the real model can run the model-marked tests without a download)
- [x] 1.3 `poc/minijev.lmstudio.env` points `MINIJEV_ENGINE` at `astral_models:load_engine`; `FakeEngine` stays in minijev. The shipped `minijev.env` and the default stay local (decided: a default that needs a sibling path would break `uv run pytest`, the CLI and the quick start)
- [x] 1.4 Model-marked tests (engine-aware: `tol(engine)`, `need_local`, `need_capability` in `poc/tests/conftest.py`): tiny local model 22 pass, 4 fail (random weights), 1 skip, same on `Engine` and `LocalEngine`; real GGUF through llama.cpp 21 pass, 6 skip; LM Studio 19 pass, 8 skip. Real Qwen2.5-0.5B weights (downloaded later, 953 MB): `Engine` and `LocalEngine` give exactly equal logits (`torch.equal`) in all modes and on all 4 trained adapters; model-marked tests 23 pass, 3 fail (they need the app's 1.5B model) on both engines. No adapter experiment on the test splits was re-run (they were scored once; results are frozen)
- [x] 1.5 README and W19 updated (minijev session). No glossary term changed. The Findings and Data pages need no change: no result changed
