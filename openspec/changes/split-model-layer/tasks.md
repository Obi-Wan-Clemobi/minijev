## 0. Decide

- [ ] 0.1 The user answers the open decisions in `proposal.md`

## 0b. Extract the mechanism (minijev side, branch `tree-module`)

- [x] 0.2 Move `pack`, `pack_tree` and the three readout modes into `src/minijev/tree.py` (torch only); `Engine` calls them
- [x] 0.3 Model-marked tests get their engine through `load_engine` (`poc/tests/conftest.py: make_engine`)
- [ ] 0.4 Run the three model-marked groups once the weights are on this Mac (not run: no weights)

## 1. Move (not started)

- [ ] 1.1 Create `astral-codex/models/` with its own `pyproject.toml` and the same pins
- [x] 1.2a Move `remote.py` to `astral_models/remote.py`; `FakeEngine` made standalone; minijev default is local; `MINIJEV_BACKEND`, `MINIJEV_BASE_URL`, `MINIJEV_PARALLEL` removed (2026-12-04)
- [ ] 1.2b Move `train_lora.py`, `download_model.py`, the weight-loading half of `Engine` (blocked: no weights on this Mac to run the model-marked tests; the user decides on a Qwen2.5-0.5B download) (the model layer imports `engine_api` and `tree`)
- [ ] 1.3 Point `MINIJEV_ENGINE` at `astral_models:load_engine`; keep `FakeEngine` in minijev
- [ ] 1.4 Run the model-marked tests and one adapter experiment against the moved code
- [ ] 1.5 Update README, the Findings, Weaknesses and Data pages, and the glossary
