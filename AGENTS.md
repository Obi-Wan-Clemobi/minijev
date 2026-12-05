# minijev — Project Writing Rules

The general writing rules (modified ASD-STE100) are in `~/.agents/AGENTS.md`. They apply
to all written output in this repo: docs (`README.md`, `docs/*.md`), code comments, commit
messages, and the agent chat replies. This file adds the project-specific rules.

## Evidence labels

Use the labels from RESEARCH.md:
- **Stated**: TypeSafe says it (docs, launch blog, FAQ, press quotes). Give the source.
- **Observed**: visible in real Jev outputs or third-party measurements.
- **Inferred**: our reasoning. It can be wrong.
- **Measured**: a result from our own POC runs.
- Say "unknown" when nobody outside TypeSafe knows.

## Terms

Normal ML terms are allowed (for example: logit, calibration, forward pass, tokenizer).
Define each term on first use in each document.

## Glossary

Add a term here when a document defines it. Use the term exactly as written. The
"Do not use" column lists synonyms that must not replace the term.

| Term | Meaning | Do not use |
|------|---------|------------|
| Jev | TypeSafe's product: text in, typed and calibrated probabilistic decisions out. | |
| minijev | This project: a small, local, open re-creation of the idea behind Jev. | |
| POC | The proof of concept in `poc/`. | |
| state | The input text of a request. All questions share it. A specific state can be named ("the GDPR article"). | document, text, context (for the input slot) |
| question | One typed item in a request: a Noul, a Choice, or a Score. | query, prompt (for one item) |
| branch | The tokens for one question (or one Score level) that follow the state. A branch sees only the state and itself. | fork, path |
| option | One allowed answer of a Choice. | answer (for the allowed set), class |
| level | One point on a Score scale, numbered 0 to n−1. | grade, bucket |
| label | The token the model is asked to produce for an option or answer (`A`, `B`, `Yes`, `No`). | letter (except when the label is a letter) |
| Noul | A yes/no question. Returns P(yes). | boolean question |
| Choice | A question with a fixed set of options. Returns one option and probabilities. | classification question |
| Score | A question on an ordered scale of levels. Returns the expected level and probabilities. | rating question |
| prefill | The model processes input tokens. All input tokens go through the model together. | read, reading (for input tokens) |
| generate | The model produces output tokens, one model pass per token. The phase is called decode. | write, writing (for output tokens) |
| readout | Take the probabilities of the label tokens at one position, from one forward pass. No tokens are generated. | read (for probabilities) |
| generation baseline | An LLM that generates its answer as text, which code then parses. | "the LLM way" |
| packed | The mode that runs the state and all branches as one sequence, with an attention mask between branches. | |
| fine-tune | Train an existing model further on labelled examples, so that its weights change. | retrain |
| LoRA | Low-Rank Adaptation: a fine-tune that freezes the model and trains small added matrices. | |
| adapter | The trained LoRA weights, stored apart from the model and merged into it at load. | |
| flow | A state machine of steps: each answer picks the next step, until DONE. | workflow, graph |
| step | One node of a flow: one question, and its transitions. Other kinds of step keep their qualifier: optimizer step, decode step. | state, stage, node (in docs) |
| transition | A link from one answer of a step (and an optional confidence condition) to the next step. Called "arrow" in the UI. | edge (in docs) |
| session | One Claude Code conversation, stored as one `.jsonl` log. | conversation, transcript (for the log) |
| call | One tool use in a session. | tool call (after first use), action |
| turn | One message that the user typed, with the calls that follow it. | |
| decision pattern | A mapping from a request and the work so far to the next kind of step, that holds across projects. | habit, heuristic |
| domain | What a project is about (board games, travel). | topic, subject |
| fold | One leave-one-project-out split: one held-out project is test, and the other projects give train and val. | |
| CV group | One of 5 groups of whole sessions for cross-validation. It holds out sessions, not a project. | fold (for a CV group) |
| fan-out step | A flow step that asks several independent questions, answered in one forward pass. | parallel step, branch step |
| hand-off | Ending a flow at `ESCALATE`, so that the large model makes the decision. | fallback, delegation |

## Specs (OpenSpec)

Planned work is written as OpenSpec changes in `openspec/changes/` (proposal, design, delta specs, tasks) before it is
built. `openspec/specs/` holds the current requirements. Commands: `/opsx:propose`, `/opsx:apply`, `/opsx:archive`,
and `openspec validate <change> --strict`.

## Keep the app pages current

The app's Data, Findings and Weaknesses pages show the project state. Update them in the same commit as the work that
changes them:
- **Data** (`/data`) shows `docs/DATA.md`. Update it when a dataset, split, version or data rule changes.
- **Weaknesses** (`/weaknesses`) shows `docs/WEAKNESSES.md`. Add, change or close an entry when a result finds, fixes
  or measures a weakness. Keep its summary table in step with the entries.
- **Findings** (`/findings`) shows the committed results in `poc/results/` through `/v1/results`. When a new
  experiment result is committed there, add it to the page (`web/app/findings/page.tsx`). Results under
  `~/.minijev-private` are private: summarize them in `docs/SESSIONS_METHOD.md` and in the Weaknesses register instead.

Before a commit that adds a result, check the three pages on http://localhost:3000.
