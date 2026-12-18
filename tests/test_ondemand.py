"""UI-first server: models are downloaded/loaded when picked; runtime lookup for a pip install; quiet access log (no weights, no network)."""

import logging
import time
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from donglaotts import cli  # noqa: E402
from donglaotts.serve import app as server  # noqa: E402
from donglaotts.serve import backends  # noqa: E402


def test_serve_does_not_preload_by_default():
    args = cli._build_parser().parse_args(["serve"])
    assert args.preload is False
    assert cli._build_parser().parse_args(["serve", "--preload"]).preload is True


def _runtime(root):
    (root / "tools").mkdir(parents=True)
    (root / "build-x86-avx2").mkdir()
    (root / "tools" / "dtts_py.py").write_text("")
    (root / "build-x86-avx2" / "libdtts_c.so").write_text("")


def test_runtime_is_found_in_the_user_cache_for_a_pip_install(tmp_path, monkeypatch):
    """A wheel has no `cpp/` next to it: the runtime unpacked into <DONGLAOTTS_HOME>/cpp must be used."""
    monkeypatch.setattr(backends, "__file__", str(tmp_path / "site" / "donglaotts" / "serve" / "backends.py"))
    monkeypatch.delenv("DONGLAOTTS_CPP", raising=False)
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    assert backends.cpp_files() is None
    _runtime(tmp_path / "home" / "cpp")
    py, lib = backends.cpp_files()
    assert py.name == "dtts_py.py" and lib.name == "libdtts_c.so" and "home" in str(lib)


def test_env_runtime_wins(tmp_path, monkeypatch):
    _runtime(tmp_path / "mine")
    monkeypatch.setenv("DONGLAOTTS_CPP", str(tmp_path / "mine"))
    assert backends.cpp_files()[1].parent.parent == tmp_path / "mine"


def test_missing_runtime_error_says_how_to_fix(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    monkeypatch.setattr(backends, "cpp_files", lambda: None)
    with pytest.raises(ValueError, match="C\\+\\+ runtime is not found"):
        server.create_app("owner/repo", variants=["gguf-f16"], device="cpu", voices_dir=str(tmp_path))


def test_only_f16_is_recommended(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    monkeypatch.setattr(backends, "cpp_files", lambda: (tmp_path / "x.py", tmp_path / "x.so"))
    client = TestClient(server.create_app("owner/repo", device="cpu", voices_dir=str(tmp_path)))
    models = client.get("/api/info").json()["models"]
    assert [k for k, v in models.items() if v["recommended"]] == ["gguf-f16"]
    assert {"gguf-f16", "gguf-q8_0", "gguf-f32"} <= set(models)


def test_picking_a_model_downloads_and_loads_it_in_the_background(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    app = server.create_app("owner/repo", variants=["student", "onnx"], device="cpu", voices_dir=str(tmp_path))
    client = TestClient(app)
    fetched = []
    monkeypatch.setattr(server.backends, "fetch", lambda release, remote, v: fetched.append(v))
    monkeypatch.setattr(server.backends, "load", lambda *a: SimpleNamespace(device=torch.device("cpu")))

    def state():
        return client.get("/api/system").json()["models"]["onnx"]["state"]

    assert state() == "not_downloaded"  # the server started without downloading anything
    r = client.post("/api/models/onnx/load")
    assert r.status_code == 202
    for _ in range(100):
        if state() == "ready":
            break
        time.sleep(0.05)
    assert state() == "ready" and fetched == ["onnx"]
    assert client.get("/api/system").json()["models"]["student"]["state"] == "not_downloaded"  # others untouched
    assert client.post("/api/models/onnx/load").status_code == 202 and fetched == ["onnx"]  # already loaded: no work
    assert client.post("/api/models/teacher/load").status_code == 400  # not enabled


def _record(path, status):
    return logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        "",
        0,
        '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:1", "GET", path, "1.1", status),
        None,
    )


@pytest.mark.parametrize(
    ("path", "status", "logged"),
    [
        ("/static/img/icon.svg?v=2e71b2212f", 304, False),
        ("/static/app.js?v=1", 200, False),
        ("/api/system", 200, False),
        ("/static/missing.js", 404, True),
        ("/api/system", 500, True),
        ("/api/tts", 200, True),
        ("/", 200, True),
    ],
)
def test_access_log_hides_only_routine_ui_traffic(path, status, logged):
    assert cli._QuietAccess().filter(_record(path, status)) is logged
