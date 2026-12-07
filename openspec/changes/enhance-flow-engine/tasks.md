## 1. Engine

- [x] 1.1 Cached request: state is the request; decisions go into the question block; count prefill tokens per run
- [ ] 1.2 Re-run the existing flow templates; list the answers that change (needs the model; after the pilot training)
- [x] 1.3 Fan-out steps: several questions per step, one request; transitions test any of them; `check` rules
- [x] 1.4 `options_from` for Choice steps; `check` fails on a missing map entry
- [x] 1.5 Ranked options in Choice decision events
- [x] 1.6 `ESCALATE` terminal and `escalated` status
- [x] 1.7 Tests for 1.1 to 1.6 in `poc/tests/test_flows.py`

## 2. API and page

- [x] 2.1 API: accept and return the new step fields and events
- [x] 2.2 State machine page: fan-out steps, option maps, ranked options, the ESCALATE target (canvas and editor
      checked in the browser; the run trace of a real run is checked in 3.2, after the pilot training)

## 3. Example

- [x] 3.1 A flow template for "kind of work, then tool" with a hand-off exit, using the `work_kind` table of
      `add-decision-patterns`
- [ ] 3.2 Measure prefill tokens and latency of that flow, before and after 1.1 and 1.3

## 4. Docs

- [x] 4.1 Add "fan-out step" and "hand-off" to the CLAUDE.md glossary, and define them in the flow docs
- [ ] 4.2 Follow-up: when a step is removed, or its answers change, update the options_from maps that use it (check()
      already reports the mismatch)

## Removed (2026-12-07)

- [x] `src/minijev/flows.py`, `poc/tests/test_flows.py`, the `/v1/flows` endpoints, `poc/flows/` and the State machine page were removed from minijev (one commit; `git revert` restores them). The flow model and run loop live in astral-codex (`framework/src/astral/flows.py`, 3 templates in `framework/examples/flows/`, `astral serve`). Before the removal the three templates were checked equal to `astral.flows.from_minijev` of minijev's files, and astral's 290 tests passed. minijev kept `judge.ask`, `minijev.step.decide` and the frozen contract.
