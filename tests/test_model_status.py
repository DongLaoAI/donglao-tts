"""Status must remain available while a first-use request holds the loader lock."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from donglaotts.serve import app as server  # noqa: E402


def test_first_use_status(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    app = server.create_app("owner/repo", variants=["student", "onnx"], device="cpu", voices_dir=str(tmp_path))
    client = TestClient(app)
    engine = app.state.engine
    downloading, loading, advance, finish = Event(), Event(), Event(), Event()

    def fetch(*args):
        downloading.set()
        assert advance.wait(5)

    def load(*args):
        loading.set()
        assert finish.wait(5)
        return SimpleNamespace(device=torch.device("cpu"))

    def state():
        return client.get("/api/system").json()["models"]["onnx"]["state"]

    monkeypatch.setattr(server.backends, "fetch", fetch)
    monkeypatch.setattr(server.backends, "load", load)
    assert state() == "not_downloaded"
    with ThreadPoolExecutor() as pool:
        job = pool.submit(engine.model, "onnx")
        assert downloading.wait(5)
        assert state() == "downloading"
        advance.set()
        assert loading.wait(5)
        assert state() == "loading"
        finish.set()
        job.result()
    assert state() == "ready"
    engine._models["student"] = SimpleNamespace(device=torch.device("cuda:1"))
    assert engine.model_status("student")["device"] == "cuda:1"
    assert engine.model_status("onnx")["device"] == "cpu"


def test_load_failure_and_retry(tmp_path, monkeypatch):
    engine = server.Engine(str(tmp_path), ["onnx"], "cuda", tmp_path, False)
    assert engine.model_status("onnx") == {"state": "unloaded", "device": "cpu"}

    def fail(*args):
        raise OSError("missing file")

    monkeypatch.setattr(server.backends, "load", fail)
    with pytest.raises(server.HTTPException):
        engine.model("onnx")
    assert engine.model_status("onnx")["state"] == "error"
    monkeypatch.setattr(server.backends, "load", lambda *_: SimpleNamespace(device=torch.device("cpu")))
    engine.model("onnx")
    assert engine.model_status("onnx")["state"] == "ready"


def test_two_releases_are_listed_together(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    weights = "owner/DongLao-TTS-v1,owner/DongLao-TTS-v2"
    app = server.create_app(weights, variants=["student", "onnx"], device="cpu", voices_dir=str(tmp_path))
    info = TestClient(app).get("/api/info").json()
    assert {k for k, m in info["models"].items() if m["enabled"]} == {"student", "onnx", "student@v2", "onnx@v2"}
    assert info["models"]["student"]["label"] == "DongLao-TTS-v1-student-PyTorch"
    assert info["models"]["onnx@v2"]["label"] == "DongLao-TTS-v2-student-ONNX"
    assert app.state.engine.sources["onnx@v2"][1:] == ("owner/DongLao-TTS-v2", "onnx")
    with pytest.raises(ValueError):
        server.create_app("owner/DongLao-TTS-v2,other/DongLao-TTS-v2", voices_dir=str(tmp_path))
