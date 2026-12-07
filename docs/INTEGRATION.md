# Using minijev from another project

This guide is for a project that calls minijev: an app, a script or the astral-codex adapter. It describes the
contract, the limits and the rules for private input. Evidence labels follow RESEARCH.md.

## How to call it

Use the library call. It is synchronous and needs no server.

1. Install a pinned version of the `minijev` package. Do not use `PYTHONPATH` to a sibling checkout.
2. Get an engine: `from minijev.loader import load_engine`, then `engine = load_engine()`.
3. Call `ask(engine, {"state": text, "questions": {...}}, settings=Settings())`.

Each question has a `type` (`noul`, `choice` or `score`), `instructions`, and `criteria` for a Choice or a Score.
The answer holds the value, `probabilities` and `confidence`. All questions of one request share one pass over the
state. Write concrete questions: a vague question is read literally (W8).

## Frozen response (schema_version 1)

`from minijev.step import decide` is the synchronous call. `minijev ask --json - --minimal` is the CLI (JSON on
stdin). `/v1/ask` with `"minimal": true` is the HTTP form. All return `{schema_version, run, model, answers, usage}`.
Each answer holds `type`, `label`, `confidence` (0 to 1) and `unsure`. `unsure_below=C` sets the label `unsure` when
the confidence is below C. A Noul confidence is |2p - 1|. `logprobs=True` adds `probabilities`. `run` is a new random
id per call. A change to these fields raises `schema_version`.

## Choose the engine

`MINIJEV_ENGINE=module:callable` selects the engine. The default is the local `Engine` in this package. The model
layer in `astral-codex/models/` provides engines for LM Studio and llama.cpp
(`MINIJEV_ENGINE=astral_models:load_engine`). minijev loads the model layer by name and never imports it.

The model layer can import only three minijev modules: `minijev.engine_api`, `minijev.tree` and `minijev.prompt`.
A change to the public names in these modules raises the minijev version.

## Concurrent requests

Each engine has a `serial` flag. A serial engine runs one request at a time. The server holds one lock for it. A
non-serial engine, such as a remote server, takes no lock. An engine without the flag takes the lock.

## Private input

1. Call the library function `ask()` without `debug`. Do not use the HTTP endpoint.
2. Do not store the whole response of `/v1/ask`. It holds the question text and the settings.
3. Store only a salted hash, lengths, the per-option log-probabilities, the label and its source, the model name and
   the prompt hash.

Calibration needs only the per-option scores and the labels, not the text. If the prompt or the model changes, private
data needs fresh labels.

## What it does not do

- It cannot write free-form text.
- Its abstain output is a confidence threshold, valid only after calibration on your own labeled data (W3). No
  labeled data measures the threshold yet (size 0).
- Calibration was fitted on BoolQ and AG News. It does not transfer to a new domain (Measured, W3).
- Long states lose details (Measured to 8k tokens, W11). Agent-routing questions did not beat simple baselines (W20).
- The split was tested on Qwen2.5-0.5B only. The tests for the 1.5B app model have not run (WEAKNESSES.md, W19).
