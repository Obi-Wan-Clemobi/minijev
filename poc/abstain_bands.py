"""Hit rate by confidence band for the unsure label (D11). Real weights, frozen splits, uncalibrated.

    HF_HUB_OFFLINE=1 uv run python abstain_bands.py OUT.json [--test]

Default: the val split (choose a threshold). --test: the test split (report only; run once after choosing).
BoolQ gives a Noul (200 val, 300 test), AG News gives a Choice (200 val, 400 test).
"""
import json
import sys
import time

import data
from minijev.fixtures import AG_OPTIONS, AG_QUESTION
from minijev.loader import load_engine
from minijev.settings import Settings
from minijev.step import decide

split = "test" if "--test" in sys.argv else "val"
out_path = sys.argv[1]
engine = load_engine()
s = Settings(calibration="none")
keys = list(AG_OPTIONS)
rows = []
t0 = time.time()
for ds in ("boolq", "ag_news"):
    for i, ex in enumerate(data.load_split(ds, split)):
        if ds == "boolq":
            q = {"type": "noul", "instructions": ex["question"][0].upper() + ex["question"][1:] + "?"}
            state, truth = ex["passage"], "yes" if ex["y"] in (1, True, "true") else "no"
        else:
            q = {"type": "choice", "instructions": AG_QUESTION, "criteria": AG_OPTIONS}
            state, truth = ex["text"], keys[int(ex["y"])]
        a = decide(state, {"q": q}, engine=engine, settings=s)["answers"]["q"]
        # unsure_below only relabels, so the model's own label is the label with no threshold
        rows.append({"dataset": ds, "confidence": a["confidence"], "correct": a["label"] == truth})
        if (i + 1) % 100 == 0:
            print(ds, i + 1, f"{time.time() - t0:.0f}s", flush=True)
json.dump({"split": split, "model": engine.name, "rows": rows}, open(out_path, "w"))
