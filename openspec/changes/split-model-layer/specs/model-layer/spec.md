## ADDED Requirements

### Requirement: minijev reaches the model layer only through the engine entry point

Code in `src/minijev/` SHALL NOT import the model-layer package. The model layer SHALL be loaded through
`MINIJEV_ENGINE=module:callable`. The model layer SHALL NOT import minijev code other than the contract modules `minijev.engine_api`,
`minijev.tree` and `minijev.prompt`. minijev SHALL load the model layer by name and SHALL NOT import it.

#### Scenario: Import check
- **WHEN** `minijev.judge` and `minijev.loader` are imported with the model-layer package installed
- **THEN** the model-layer package is not in `sys.modules`

### Requirement: Weights, adapters and training live in the model layer

Weight loading, LoRA training, adapters and model downloads SHALL live in `astral-codex/models/`, a uv project with its
own `pyproject.toml`. The readout mechanism (`minijev/tree.py`: `pack`, `pack_tree`, `readouts`), prompts, calibration, flows, the web app and the
experiments SHALL stay in minijev.

#### Scenario: Adapter experiment
- **WHEN** an experiment runs with `--adapter`
- **THEN** it gets its engine through `load_engine`, and the result matches the result before the move within
  the tolerance of the existing tests

### Requirement: The readout mechanism is torch-only

`minijev/tree.py` SHALL NOT import `transformers`. `Engine` SHALL call it and return the same readouts as before.

#### Scenario: Import check
- **WHEN** `minijev.tree` is imported
- **THEN** `transformers` is not in `sys.modules`

### Requirement: The contract modules do not need transformers

`minijev.engine_api`, `minijev.prompt` and `minijev.tree` SHALL NOT import `transformers`. Importing the `minijev`
package imports torch (through `minijev.primitives`); the model layer needs torch anyway. A change to the public names
of a contract module SHALL raise the `minijev` version.

#### Scenario: Import check
- **WHEN** `minijev.engine_api`, `minijev.prompt` and `minijev.tree` are imported
- **THEN** `transformers` is not in `sys.modules`
