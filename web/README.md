# minijev playground (web)

A local web page for minijev: build a request, read the typed answers, turn the calibration dials, compare the
readout with generation, and look inside the packed forward pass. It calls the API in `../src/minijev/api/server.py`.

Run both parts (two terminals):

1. `cd poc && uv run minijev serve --port 8000`. The first start downloads the model in `poc/minijev.env` (~3 GB for 1.5B).
2. `cd web && npm install && npm run dev`, then open http://localhost:3000.

The API address comes from `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`).

| Page | What it shows |
|---|---|
| Playground | The question editor (Noul, Choice options, Score levels, or raw JSON), the answers, and the calibration dials. The dials re-score the returned logits in the page (`lib/scoring.ts`), so they need no model run. |
| Compare | Everything uses the same model; only the way of getting the answer changes. 1: your request answered in minijev's JSON format, read out vs written freely vs written with the format enforced. 2: quality on questions with known answers (E11). 3: other ways to ask several questions, and the recorded 13-question speed results. |
| State machine | Build a flow on a canvas (React Flow): each step asks one question, and its answer picks the arrow to the next step. Arrows can require a minimum confidence. Run a flow on a request; the server streams one decision per step, so each step lights up when it is decided. Templates, save and reload, export and import. Files: `app/flows/`, `components/flows/`, `lib/flow.ts`. `NEXT_PUBLIC_FLOWS_BACKEND=minijev` (default) uses the flow endpoints of the minijev server. `=astral` uses `astral serve` (`NEXT_PUBLIC_ASTRAL_URL`, default `http://127.0.0.1:8787`): paste its token in the toolbar (kept in `sessionStorage` only). `lib/astralFlow.ts` converts the flow at the API boundary and shows `decide` steps only. |
| Under the hood | The prefix tree, the attention mask to scale, and the tokens of each branch with their position ids. |
| Findings | Charts from `poc/results/*.json`: calibration, the option-order flaw and its fixes (E13), template sensitivity (E15), and the LoRA fine-tune before and after (E20). |
| Data | The data card (`docs/DATA.md`), every `data.py check` claim re-run on load, the split balance, and the held-out results (E14). |
| Weaknesses | The register in `docs/WEAKNESSES.md` as expandable rows with filters. The page reads the file on every load, so an edit shows at once. |

Checks: `npm test` compares `lib/scoring.ts` with the Python `answer()` on 60 fixture cases
(`poc/tests/scoring_fixture.py` writes them), and tests the flow conversion in `lib/flow.ts`. `npm run lint` and `npx tsc --noEmit` check the code.


## Open the State machine page on astral flows (two commands)

The page can run flows from `astral serve` (decide, generate, command and Claude steps). Use two terminals.

1. Start astral serve. It binds 127.0.0.1 only and prints a token at every start. Copy the line `token: ...`.

       cd ~/Code/minijev/poc
       PYTHONPATH=~/Code/astral-codex/framework/src uv run python -m astral.cli serve --origin http://localhost:3000

   The port is 8787 and the allowed origin must be the exact address of the page (port 3000). Run it from `poc/`, so that
   the decide spell finds `minijev.env` and the calibration. For a trial that leaves your files alone, put
   `ASTRAL_CONFIG_DIR=/tmp/x ASTRAL_STATE_DIR=/tmp/y` before the command.
2. Start the page with the astral backend.

       cd ~/Code/minijev/web
       NEXT_PUBLIC_FLOWS_BACKEND=astral npm run dev -- --port 3000

3. Open http://localhost:3000/flows, paste the token in the toolbar field (kept in `sessionStorage` only) and press Connect.
   Pick a template (for example `change-entry` or `customer-triage`) and press Run. A `command` step needs an approved
   grant (`astral grants allow`); without it the run hands back at that step.

Steps of other spells are shown and kept as they are: the page edits decide steps only. The line under the canvas lists what is
offloaded, what Claude does and what Claude keeps. A Claude part is the dashed box "Claude does": the run stops there.
