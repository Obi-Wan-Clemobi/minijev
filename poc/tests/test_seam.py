"""The engine seam: ask() runs on any engine, and the engine is chosen by MINIJEV_ENGINE. No model needed."""
import subprocess
import sys

import pytest

from minijev import ask
from minijev.engine_api import NeedsLocalModel, require_local
from minijev.fake import FakeEngine
from minijev.loader import load_engine
from minijev.settings import Settings

RAW = Settings(calibration="none")  # the answers must not depend on the shipped minijev.env

NOUL = {"state": "The card was charged twice.", "questions": {"q": {"type": "noul", "instructions": "Is it urgent?"}}}
CHOICE = {"state": "x", "questions": {"q": {"type": "choice", "instructions": "Which?", "criteria": {"a": "A", "b": "B", "c": "C"},
                                            "choice_mode": "listwise"}}}


def test_ask_noul_on_a_fake_engine():
    out = ask(FakeEngine(), NOUL, settings=RAW)
    assert abs(out["answers"]["q"]["noul"] - 0.9) < 0.01


def test_ask_choice_on_a_fake_engine_picks_the_first_class():
    out = ask(FakeEngine(), CHOICE, settings=RAW)
    assert out["answers"]["q"]["choice"] == "a"


def test_minijev_engine_selects_the_engine(monkeypatch):
    monkeypatch.setenv("MINIJEV_ENGINE", "minijev.fake:load")
    assert isinstance(load_engine(), FakeEngine)


def test_bad_engine_setting_fails_clearly(monkeypatch):
    monkeypatch.setenv("MINIJEV_ENGINE", "not-an-entry-point")
    with pytest.raises(AssertionError, match="module:callable"):
        load_engine()


def test_remote_style_engine_has_no_local_model():
    with pytest.raises(NeedsLocalModel, match="local model"):
        require_local(FakeEngine(), "generation")


def test_judge_and_loader_do_not_load_the_model_code():
    code = "import sys, minijev.judge, minijev.loader; assert 'minijev.engine' not in sys.modules and 'transformers' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


def test_path_variables_are_not_unknown_settings(monkeypatch):
    for name in ("MINIJEV_ENV_FILE", "MINIJEV_CALIBRATION_DIR", "MINIJEV_DATA_DIR"):
        monkeypatch.setenv(name, "/tmp/x")
    Settings.load()  # must not raise "unknown settings"
