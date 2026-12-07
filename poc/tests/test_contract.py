"""The frozen ask() contract (D11): schema_version, the minimal response, the unsure label, the library call and
the CLI. No model needed: a fake engine gives P = 0.9 to the first class of each branch."""
import json

import pytest
from fastapi.testclient import TestClient

import minijev.api.server as server
from minijev import ask
from minijev.judge import confidence_of
from minijev.fake import FakeEngine
from minijev.settings import Settings
from minijev.step import decide

RAW = Settings(calibration="none")
QS = {
    "urgent": {"type": "noul", "instructions": "Is it urgent?"},
    "team": {"type": "choice", "instructions": "Which team?", "choice_mode": "listwise",
             "criteria": {"billing": None, "tech": None, "sales": None}},
    "tone": {"type": "score", "instructions": "How upset?", "score_mode": "listwise",
             "criteria": ["calm", "annoyed", "angry"]},
}
REQ = {"state": "Payouts failed.", "questions": QS}
ANSWER_FIELDS = {"type", "label", "confidence", "unsure"}


def test_full_response_has_schema_version():
    out = ask(FakeEngine(), REQ, settings=RAW)
    assert out["schema_version"] == 1 and set(out) == {"schema_version", "model", "answers", "usage"}
    assert "unsure" not in out["answers"]["urgent"]  # no threshold: the full answers are unchanged


def test_minimal_response_fields_are_frozen():
    out = ask(FakeEngine(), REQ, settings=RAW, minimal=True)
    assert set(out) == {"schema_version", "run", "model", "answers", "usage"}
    assert not {"debug", "questions", "settings"} & set(out)
    for a in out["answers"].values():
        assert set(a) == ANSWER_FIELDS and 0 <= a["confidence"] <= 1 and a["unsure"] is False
    assert [out["answers"][q]["label"] for q in QS] == ["yes", "billing", "calm"]
    assert out["run"] != ask(FakeEngine(), REQ, settings=RAW, minimal=True)["run"]  # a new id per call


def test_logprobs_are_off_unless_asked():
    out = ask(FakeEngine(), REQ, settings=RAW, minimal=True, logprobs=True)
    assert out["answers"]["urgent"]["probabilities"] == pytest.approx({"yes": 0.9, "no": 0.1})
    assert set(out["answers"]["team"]["probabilities"]) == {"billing", "tech", "sales"}


def test_unsure_below_threshold():
    # fake engine confidences: noul 0.80, choice 0.85, score 0.775 (first class has P = 0.9)
    lo = ask(FakeEngine(), REQ, settings=RAW, minimal=True, unsure_below=0.5)
    assert not any(a["unsure"] for a in lo["answers"].values())
    hi = ask(FakeEngine(), REQ, settings=RAW, minimal=True, unsure_below=0.82)
    assert [(a["label"], a["unsure"]) for a in hi["answers"].values()] == [("unsure", True), ("billing", False),
                                                                           ("unsure", True)]
    assert all(a["label"] == "unsure" for a in ask(FakeEngine(), REQ, settings=RAW, minimal=True,
                                                    unsure_below=0.99)["answers"].values())


def test_unsure_in_the_full_response_keeps_the_probabilities():
    out = ask(FakeEngine(), REQ, settings=RAW, unsure_below=0.82)
    assert out["answers"]["urgent"]["unsure"] is True and "noul" in out["answers"]["urgent"]
    assert out["answers"]["team"]["choice"] == "billing"


def test_decide_is_the_sync_library_call():
    out = decide("Payouts failed.", QS, engine=FakeEngine(), unsure_below=0.9, settings=RAW)
    assert out["schema_version"] == 1 and out["answers"]["urgent"]["label"] == "unsure"


def test_decide_loads_the_engine_by_name(monkeypatch):
    monkeypatch.setenv("MINIJEV_ENGINE", "minijev.fake:load")
    assert decide("x", {"q": QS["urgent"]}, settings=RAW)["answers"]["q"]["label"] == "yes"


def test_cli_minimal_from_stdin(monkeypatch, capsys):
    import io
    from minijev.cli import main
    monkeypatch.setenv("MINIJEV_ENGINE", "minijev.fake:load")
    monkeypatch.setenv("MINIJEV_CALIBRATION", "none")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(REQ)))
    main(["ask", "--json", "-", "--minimal", "--unsure-below", "0.82"])
    out = json.loads(capsys.readouterr().out)
    assert out["answers"]["urgent"]["label"] == "unsure" and set(out) >= {"schema_version", "run"}


def test_http_minimal(monkeypatch):
    monkeypatch.setattr(server, "_engine", FakeEngine())
    c = TestClient(server.app)
    r = c.post("/v1/ask", json={**REQ, "minimal": True, "unsure_below": 0.82, "settings": {"calibration": "none"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not {"debug", "questions", "settings"} & set(body) and body["answers"]["urgent"]["label"] == "unsure"
    full = c.post("/v1/ask", json={**REQ, "settings": {"calibration": "none"}}).json()
    assert full["schema_version"] == 1 and {"debug", "questions", "settings"} <= set(full)


def astral_valid(resp: dict, questions: dict) -> None:
    """The rules of astral's validate_response (decision-schema.md v1), written out here: minijev must not import astral."""
    import math
    assert resp["schema_version"] == 1 and isinstance(resp["run"], str) and resp["run"] and resp["model"]
    for qid, q in questions.items():
        a = resp["answers"][qid]
        options = {"yes", "no"} if q["type"] == "noul" else set(q["criteria"])
        assert a["type"] == q["type"] and (a["label"] in options or a["label"] == "unsure")
        assert isinstance(a["unsure"], bool) and a["unsure"] == (a["label"] == "unsure")
        c = a["confidence"]
        assert not isinstance(c, bool) and isinstance(c, (int, float)) and math.isfinite(c) and 0 <= c <= 1
        if "probabilities" in a:
            assert set(a["probabilities"]) == options
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in a["probabilities"].values())


@pytest.mark.parametrize("score_criteria", [["calm", "annoyed", "angry"], {"calm": None, "annoyed": None, "angry": None}])
@pytest.mark.parametrize("threshold", [None, 0.82, 0.99])
def test_response_meets_the_astral_schema(score_criteria, threshold):
    qs = {**QS, "tone": {**QS["tone"], "criteria": score_criteria}}
    for logprobs in (False, True):
        resp = decide("Payouts failed.", qs, engine=FakeEngine(), unsure_below=threshold, logprobs=logprobs, settings=RAW)
        astral_valid(resp, qs)


@pytest.mark.parametrize("score,level", [(0.49, "calm"), (0.5, "annoyed"), (1.5, "angry"), (2.5, "angry"), (-0.2, "calm")])
def test_score_label_rounds_half_up(score, level):
    from minijev.judge import label_of
    legend = {"0": "calm", "1": "annoyed", "2": "angry"}
    assert label_of({"type": "score", "score": score, "legend": legend}) == level


def test_minimal_confidence_and_probabilities_are_unrounded():
    """An arrow at a threshold must not be shifted: the minimal confidence is the exact value of the full response."""
    full = ask(FakeEngine(), REQ, settings=RAW, debug=True)
    mini = ask(FakeEngine(), REQ, settings=RAW, minimal=True, logprobs=True)
    for qid in QS:
        assert mini["answers"][qid]["confidence"] == confidence_of(full["answers"][qid])
    p = mini["answers"]["urgent"]["probabilities"]["yes"]
    assert mini["answers"]["urgent"]["confidence"] == abs(2 * p - 1) != round(abs(2 * p - 1), 4)
    c = mini["answers"]["urgent"]["confidence"]  # the threshold equals the confidence: not unsure (unsure only below it)
    assert ask(FakeEngine(), REQ, settings=RAW, minimal=True, unsure_below=c)["answers"]["urgent"]["unsure"] is False
