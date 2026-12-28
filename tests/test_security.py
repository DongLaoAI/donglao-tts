"""Regressions for the pre-release security review. Needs no weights."""

import urllib.request

import numpy as np
import pytest

from donglaotts._hf import _Redirect
from donglaotts.resample import resample


def test_resample_rejects_forged_rates():
    for rate in (1, 2_000_003, 20_000_000):
        with pytest.raises(ValueError):
            resample(np.zeros(100, np.float32), rate, 24000)


def test_token_is_not_sent_to_another_host():
    req = urllib.request.Request("https://huggingface.co/a", headers={"Authorization": "Bearer x"})
    follow = _Redirect().redirect_request
    assert follow(req, None, 302, "", {}, "https://cdn.example.com/f").get_header("Authorization") is None
    assert follow(req, None, 302, "", {}, "https://huggingface.co/f").get_header("Authorization") == "Bearer x"


def test_server_refuses_rebound_hosts(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    from fastapi.testclient import TestClient

    from donglaotts.serve import app as server

    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    client = TestClient(server.create_app("owner/repo", variants=["onnx"], voices_dir=str(tmp_path)))
    for host in ("127.0.0.1:8000", "localhost", "[::1]:8000", "192.168.1.5:8000"):
        assert client.get("/health", headers={"host": host}).status_code == 200, host
    assert client.get("/health", headers={"host": "attacker.example:8000"}).status_code == 403
    monkeypatch.setenv("DONGLAOTTS_ALLOWED_HOSTS", "tts.corp.lan")
    assert client.get("/health", headers={"host": "tts.corp.lan"}).status_code == 200
