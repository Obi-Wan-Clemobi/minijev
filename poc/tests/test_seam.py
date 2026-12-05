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


def test_remote_engine_requests_do_not_hold_the_server_lock():
    """A slow request on an engine without local weights must not block another request (Q14)."""
    import threading
    from fastapi.testclient import TestClient
    import minijev.api.server as server

    gate, started = threading.Event(), threading.Event()

    class Slow(FakeEngine):
        def readouts(self, prefix, branches, mode="packed"):
            if not started.is_set():
                started.set()
                assert gate.wait(10), "the first request was never released"
            return super().readouts(prefix, branches, mode)

    old, server._engine = server._engine, Slow()
    try:
        client = TestClient(server.app)
        first = threading.Thread(target=lambda: client.post("/v1/ask", json=NOUL))
        first.start()
        assert started.wait(10)
        second = client.post("/v1/ask", json=NOUL)  # returns while the first request is still blocked
        assert second.status_code == 200 and first.is_alive()
        gate.set()
        first.join(10)
    finally:
        gate.set()
        server._engine = old


def test_serial_engines_and_unflagged_engines_take_the_server_lock():
    import minijev.api.server as server

    class Serial(FakeEngine):  # no Hugging Face model, but one context that is not thread-safe
        serial = True

    class Unflagged:
        pass

    assert server.run_lock(Serial()) is server._lock
    assert server.run_lock(Unflagged()) is server._lock
    assert server.run_lock(None) is server._lock
    assert server.run_lock(FakeEngine()) is not server._lock
