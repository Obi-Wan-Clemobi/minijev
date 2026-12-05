## 0. Decide

- [ ] 0.1 The user answers the open decisions in `proposal.md`

## 1. Move (not started; blocked by 0.1)

- [ ] 1.1 Create `astral-codex/models/` with its own `pyproject.toml` and the same pins
- [ ] 1.2 Move `remote.py`, `train_lora.py`, `download_model.py`, the weight-loading half of `Engine`
- [ ] 1.3 Point `MINIJEV_ENGINE` at `astral_models:load_engine`; keep `FakeEngine` in minijev
- [ ] 1.4 Run the model-marked tests and one adapter experiment against the moved code
- [ ] 1.5 Update README, the Findings, Weaknesses and Data pages, and the glossary
