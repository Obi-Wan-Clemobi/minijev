## ADDED Requirements

### Requirement: ask() runs on any engine that follows the interface

`judge.py` and `flows.py` SHALL import the engine interface only, not `engine.py`. `ask()` SHALL return the same
response shape for every engine.

#### Scenario: Fake engine
- **WHEN** `ask()` runs a Noul and a Choice on `FakeEngine`
- **THEN** it returns typed answers, and neither `minijev.engine` nor `transformers` is imported

### Requirement: The engine is chosen by one setting

`MINIJEV_ENGINE=module:callable` SHALL name a function that takes `(model=None, **kw)` and returns an engine. A value
without a colon SHALL fail with a message that names `module:callable`.

#### Scenario: Entry point
- **WHEN** `MINIJEV_ENGINE=minijev.fake:load`
- **THEN** `load_engine()` returns a `FakeEngine`

### Requirement: Paths that need weights fail clearly without them

An engine with `supports_local = False` SHALL cause generation, `/v1/tree`, `/v1/compare` and `/v1/same_format` to
return HTTP 501 with a message that names the missing local model.

#### Scenario: Remote engine
- **WHEN** a client calls `/v1/compare` while the engine is `RemoteEngine`
- **THEN** the response is 501 and says the comparison needs a local model
