## 1. Interface

- [x] 1.1 `engine_api.py`: `Branch`, `groups`, `StateCache`, `MODES`, `EngineAPI`, `NeedsLocalModel`, `require_local`
- [x] 1.2 `judge.py` imports `engine_api` only; `minijev.Engine` loads lazily
- [x] 1.3 `loader.py` and the `MINIJEV_ENGINE` setting; CLI and API use it

## 2. Engines

- [x] 2.1 `remote.py`: `RemoteEngine` (LM Studio chat completions with logprobs)
- [x] 2.2 `fake.py`: `FakeEngine`
- [x] 2.3 `supports_local`; guards in `generation.py`, `/v1/tree`, `/v1/compare`; 501 handler

## 3. Checks

- [x] 3.1 `poc/tests/test_seam.py` (6 tests, no model); the 93 fast tests still pass
- [x] 3.2 Live: `ask`, the CLI, and the three 501 endpoints against LM Studio
- [ ] 3.3 Model-marked tests with local weights (needs the weights; not downloaded)
- [x] 3.4 Shipped `poc/minijev.env` stays local; LM Studio settings are in `poc/minijev.lmstudio.env` (user decision)
