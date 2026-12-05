## Decisions

- **Inject the engine, do not import it.** `judge.py` and `flows.py` use `prefix_ids`, `suffix_ids`, `readouts`, `yes`,
  `no`, `letters`, `name` and `tok.encode` only (Observed). Token ids are opaque to `ask()`.
- **Remote tokens are text pieces.** `RemoteEngine.tok.encode` returns `[text]`, so a list of pieces joins into the
  prompt. Label ids index a small vocabulary of label variants. `usage.input_tokens` is therefore not a token count.
- **Top-20 floor.** A label outside the top 20 gets a value just below the 20th. Measured on BoolQ val: one label side
  was at the floor in 34 of 400 calls (8.5%).
- **No behavior change to `Engine`.** Only `Branch` and friends moved, and a class flag was added.
- **Packed and kv modes stay local.** They need a forward pass with an attention mask. A remote engine sends the same
  requests in every mode.

## Risks

- The 3 model-marked tests were not run (no weights on the machine). Imports of `experiments.py`, `train_lora.py` and
  the old `minijev.engine` names were checked.
- A remote engine has no fitted calibration. `fitted` finds no file and answers stay raw.
