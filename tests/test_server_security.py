"""Request-level protections of the web server. No weights needed: no model is ever loaded here."""

import io
import wave

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402


def _wav(seconds: float, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(np.zeros(int(seconds * sr), "<i2").tobytes())
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from donglaotts.serve import app as app_mod

    monkeypatch.setattr(app_mod.backends, "available", lambda *a, **k: ["student"])
    app = app_mod.create_app(str(tmp_path), voices_dir=str(tmp_path / "v"), preload=False, max_upload_mb=1)
    return TestClient(app, base_url="http://127.0.0.1:8000")


def test_cross_origin_post_is_refused_same_origin_and_clients_without_origin_pass(client):
    data = {"name": "abc"}
    f = {"file": ("a.wav", _wav(0.5, 8000), "audio/wav")}
    assert client.post("/api/voices", data=data, files=f, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/voices", data=data, files=f, headers={"Origin": "null"}).status_code == 403
    ok = client.post("/api/voices", data=data, files=f, headers={"Origin": "http://127.0.0.1:8000"})
    assert ok.status_code == 200
    f = {"file": ("a.wav", _wav(0.5, 8000), "audio/wav")}
    assert client.post("/api/voices", data={"name": "def"}, files=f).status_code == 200  # curl / SDK: no Origin


def test_voice_names_cannot_escape_or_carry_newlines(client):
    f = {"file": ("a.wav", _wav(0.5, 8000), "audio/wav")}
    for bad in ("../x", "a/b", "", "x" * 65, "a\\b"):
        assert client.post("/api/voices", data={"name": bad}, files=f).status_code in (400, 422), repr(bad)
    assert client.get("/api/voices/..%2Fsecret/audio").status_code in (400, 404)
    assert client.get("/api/voices/abc%0A/audio").status_code == 400  # a trailing newline is not a valid name


def test_upload_limits_size_and_decoded_duration(client):
    big = {"file": ("a.wav", _wav(70, 16000), "audio/wav")}  # about 2 MB > 1 MB limit
    assert client.post("/api/voices", data={"name": "big"}, files=big).status_code == 413
    long_but_small = {"file": ("a.wav", _wav(130, 400), "audio/wav")}  # 130 s of audio in about 100 kB
    assert client.post("/api/voices", data={"name": "long"}, files=long_but_small).status_code == 413


def test_rename_voice_preserves_audio_and_invalidates_cache(client):
    engine = client.app.state.engine
    for name in ("demo", "taken"):
        assert client.post("/api/voices", data={"name": name}, files={"file": ("a.wav", _wav(0.5, 8000))}).is_success
    clip = client.get("/api/voices/demo/audio").content
    rename = "/api/voices/demo/rename"
    for invalid in ("../outside", "a/b", "  ", "..", ".", "x" * 65):
        assert client.post(rename, data={"new_name": invalid}).status_code == 400
    assert client.post(rename, data={"new_name": "taken"}).status_code == 409
    assert client.post(rename, data={"new_name": "demo"}).is_success
    assert client.get("/api/voices/demo/audio").content == clip
    cache = engine.voices_dir / "_latents"
    cache.mkdir(exist_ok=True)
    for family in ("onnx", "torch"):
        for name in ("demo", "Mai Anh"):
            engine._latents[family, name] = (1, np.zeros(1))
            (cache / f"{name}.{family}.npy").write_bytes(b"cached")
    assert client.post(rename, data={"new_name": " Mai Anh "}).json() == {"name": "Mai Anh"}
    assert not engine._latents and not list(cache.glob("*.npy"))
    assert client.post(rename, data={"new_name": "missing"}).status_code == 404
    assert client.get("/api/voices/demo/audio").status_code == 404
    assert client.post("/api/voices/Mai Anh/rename", data={"new_name": "Hà Nội"}).status_code == 200
    assert client.get("/api/voices/Hà Nội/audio").content == clip
    assert client.get("/api/voices").json() == {"voices": ["Hà Nội", "taken"]}
