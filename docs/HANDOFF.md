# minijev handoff (2026-12-07)

## Where things are

- Branch `main`, merged and pushed: the frozen `ask()` contract (`schema_version` 1, minimal response, `unsure_below`),
  `minijev.step.decide`, the CLI flags, the abstain measurements (0.5B and 1.5B) and W19 on 1.5B. Later commits are local.
- minijev is the decision-model experiment: the scoring backend (`judge.ask`, engine, torch, calibration, `decide`).
  astral-codex drives models and providers as a workflow app ("spells"). The direction: flow logic moves to astral and a
  `decide` spell calls minijev. `flows.py`, its tests, the flow endpoints and the web flow builder were removed on 2026-12-07
  (step 5 of astral's migration; one commit, `git revert` restores them). The user said to follow the coordinator (`code-de`) and astral-codex for next steps.
- The model layer is in `astral-codex/models/`. minijev loads it by name (`MINIJEV_ENGINE`) and never imports it (D10).

## Measured

- 98 fast tests pass (126 before the removal of the 28 flow tests) (`cd poc && HF_HUB_OFFLINE=1 uv run pytest -m "not model"`).
- 23 model-marked tests pass on Qwen2.5-1.5B (27 before the removal of the 4 flow model tests) through `Engine` and through `LocalEngine`.
- `Engine` and `LocalEngine` logits are identical (maximum difference 0.0) in naive, kv and packed modes on 0.5B and 1.5B.
- Abstain at `unsure_below` 0.8, test split, uncalibrated: 1.5B BoolQ coverage 0.59, hit 0.881 (base 0.773); AG News
  coverage 0.95, hit 0.832 (base 0.820). `poc/results/abstain_bands*.json`.

## Not verified

- The Findings, Data and Weaknesses pages were not loaded in a browser (no browser tool here).
- Docker build. Latency under contention on a real LM Studio server. Calibration and Score for the abstain output.

## Contract that astral calls (2026-12-07)

Call: `minijev.step.decide(state, questions, engine=None, unsure_below=None, logprobs=False, settings=None, mode="packed")`
or `minijev ask --json - --minimal [--unsure-below C] [--logprobs]` (request JSON on stdin), or `/v1/ask` with `"minimal": true`.

Request: `{"state": text, "questions": {qid: {"type": "noul|choice|score", "instructions": text, "criteria": dict|list}}}`.
- Several questions in one request are answered in ONE forward pass (fan-out). Use the question ids as keys.
- `criteria` is required for choice (2 to 26 options) and score (2 to 10 levels). A dict {"option": null} or a list is allowed.

Response: `{"schema_version": 1, "run": str, "model": str, "answers": {qid: {...}}, "usage": {"input_tokens", "output_tokens", "latency_ms"}}`.
Each answer: `type`, `label`, `confidence` (0 to 1), `unsure` (bool), and `probabilities` only with `logprobs=True`.
- Noul: label `yes` if P(yes) >= 0.5, else `no`. confidence = |2p - 1| (equals flows.outcome). probabilities {"yes","no"}.
- Choice: label is the option with the highest probability. probabilities {option: p} give the ranking (sort in the caller).
- Score: label is the level name nearest the expected level. probabilities {level name: p}. The expected level is NOT returned.
  Index of the level = position of the label in `criteria` order. The rounding is half up, floor(x + 0.5), as in flows.outcome.
- `probabilities` and `confidence` of the minimal response are unrounded (the contract; an arrow at a threshold is not shifted).
- `unsure_below=C`: label becomes `unsure` and `unsure` is true when confidence < C. The caller needs an arrow for `unsure`.
- No `raw`, no P(yes) float, no debug. `usage.input_tokens` is the cost per request.
Not in the response: `ms` per step (time the call), the state, the question text with "Decided so far" (the caller builds the instructions).

## Open items

- Remove `Engine`? The logits now match on 1.5B. Still blocked: the default engine must load without a sibling
  `PYTHONPATH` and without importing astral (D10). A draft diff exists only in a session scratchpad.
- D13 (the form of the astral dependency) is for the user to decide.
- Private inputs keep only a salted hash, lengths, per-option log-probabilities, the label and its source, the model name
  and the prompt hash.
