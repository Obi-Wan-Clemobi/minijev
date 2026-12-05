## ADDED Requirements

### Requirement: minijev reaches the model layer only through the engine entry point

Code in `src/minijev/` SHALL NOT import the model-layer package. The model layer SHALL be loaded through
`MINIJEV_ENGINE=module:callable`. The model layer SHALL NOT import minijev code other than `engine_api.py`.

#### Scenario: Import check
- **WHEN** `minijev.judge` and `minijev.loader` are imported with the model-layer package installed
- **THEN** the model-layer package is not in `sys.modules`

### Requirement: Weights, adapters and training live in the model layer

Weight loading, LoRA training, adapters and model downloads SHALL live in `astral-codex/models/`, a uv project with its
own `pyproject.toml`. The readout mechanism (`pack_tree`, `readouts`), prompts, calibration, flows, the web app and the
experiments SHALL stay in minijev.

#### Scenario: Adapter experiment
- **WHEN** an experiment runs with `--adapter`
- **THEN** it gets its engine through `load_engine`, and the result matches the result before the move within
  the tolerance of the existing tests
