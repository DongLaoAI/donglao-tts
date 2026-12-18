"""API contract of the server. Runs against the real release folder when weights/v1 exists (skipped otherwise)."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "v1"
pytestmark = pytest.mark.skipif(
    not (WEIGHTS / "pytorch" / "student" / "model.safetensors").exists(), reason="no weights/v1"
)


def _wav(seconds=4.0, sr=24000) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.1 * np.sin(2 * np.pi * 180 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from donglaotts.serve.app import create_app

    app = create_app(str(WEIGHTS), device="cpu", voices_dir=str(tmp_path_factory.mktemp("voices")), api_key="k")
    return TestClient(app)


AUTH = {"Authorization": "Bearer k"}


def test_health_is_open_and_api_needs_key(client):
    assert client.get("/health").status_code == 200
    assert client.get("/api/voices").status_code == 401
    assert client.get("/api/voices", headers=AUTH).json() == {"voices": []}


def test_voice_lifecycle_and_validation(client):
    r = client.post("/api/voices", headers=AUTH, data={"name": "demo"}, files={"file": ("a.wav", _wav())})
    assert r.status_code == 200 and r.json()["name"] == "demo"
    assert client.get("/api/voices", headers=AUTH).json()["voices"] == ["demo"]
    assert client.post("/api/tts", headers=AUTH, data={"text": "hi"}).status_code == 400  # no voice
    assert client.post("/api/tts", headers=AUTH, data={"text": "", "voice": "demo"}).status_code == 422
    assert client.delete("/api/voices/demo", headers=AUTH).status_code == 200


def test_tts_returns_wav(client):
    r = client.post(
        "/api/tts",
        headers=AUTH,
        data={"text": "Xin chào.", "seed": 0, "max_seconds": 4},
        files={"reference": ("a.wav", _wav())},
    )
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    assert float(r.headers["x-audio-seconds"]) > 0


def test_phonemize_then_speak_corrected_phonemes(client):
    """/api/phonemize returns an editable reading; /api/tts with phonemes=true speaks a corrected string as it is."""
    r = client.post("/api/phonemize", headers=AUTH, data={"text": "Xin chào."})
    assert r.status_code == 200
    ph = r.json()["phonemes"]
    assert ph.endswith(".") and "ɕ" not in ph
    assert client.post("/api/phonemize", headers=AUTH, data={"text": "x", "lang": "xx"}).status_code == 400
    r = client.post("/api/voices", headers=AUTH, data={"name": "ph"}, files={"file": ("a.wav", _wav())})
    assert r.status_code == 200
    r = client.post("/api/tts", headers=AUTH, data={"text": ph, "voice": "ph", "phonemes": "true", "max_seconds": "4"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and len(r.content) > 1000


def test_builtin_voices_list_region_and_speak(client):
    r = client.get("/api/library", headers=AUTH)
    assert r.status_code == 200
    j = r.json()
    ps = j["voices"]
    assert (
        len(ps) >= 100
        and {"id", "name", "gender", "lang", "region"} <= set(ps[0])
        and j["default"] in {p["id"] for p in ps}
    )
    assert client.get("/api/presets", headers=AUTH).status_code == 200  # old name
    pid = ps[0]["id"]
    assert client.get(f"/api/library/{pid}/audio", headers=AUTH).headers["content-type"] == "audio/mpeg"
    assert client.get("/api/library/khong-co/audio", headers=AUTH).status_code == 404
    assert client.post(f"/api/library/{pid}/region", headers=AUTH, data={"region": "x"}).status_code == 400
    assert client.post(f"/api/library/{pid}/region", headers=AUTH, data={"region": "bac"}).status_code == 200
    assert {p["id"]: p["region"] for p in client.get("/api/library", headers=AUTH).json()["voices"]}[pid] == "bac"
    client.post(f"/api/library/{pid}/region", headers=AUTH, data={"region": ""})
    for voice in (pid, f"preset:{pid}"):  # the id alone; the old "preset:" form still works
        r = client.post("/api/tts", headers=AUTH, data={"text": "Xin chào.", "voice": voice, "max_seconds": "4"})
        assert r.status_code == 200 and len(r.content) > 1000
    assert client.post("/api/tts", headers=AUTH, data={"text": "Xin chào.", "voice": "khong-co"}).status_code == 404
    # a saved voice may not take the id of a built-in voice
    r = client.post("/api/voices", headers=AUTH, data={"name": pid}, files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 409 and "built-in" in r.json()["error"]
    assert (
        client.post("/api/tts", headers=AUTH, data={"text": "Xin chào.", "voice": "preset:khong-co"}).status_code == 404
    )


def test_system_info_and_static_ui(client):
    r = client.get("/api/system", headers=AUTH)
    assert r.status_code == 200
    j = r.json()
    assert "loaded" in j and "ram" in j
    assert client.get("/api/system").status_code == 401
    assert "DongLao-TTS" in client.get("/").text
    for p in ("app.js", "app.css", "img/icon.svg"):
        assert client.get(f"/static/{p}").status_code == 200, p


def test_tts_speed_pitch_volume_and_lang(client):
    r = client.post("/api/voices", headers=AUTH, data={"name": "fx"}, files={"file": ("a.wav", _wav())})
    assert r.status_code == 200
    base = {"text": "Xin chào.", "voice": "fx", "seed": "3", "max_seconds": "4"}
    s1 = float(client.post("/api/tts", headers=AUTH, data=base).headers["X-Audio-Seconds"])
    s2 = float(
        client.post("/api/tts", headers=AUTH, data={**base, "speed": "2", "pitch": "3", "volume": "0.5"}).headers[
            "X-Audio-Seconds"
        ]
    )
    assert abs(s2 - s1 / 2) < 0.05
    assert client.post("/api/tts", headers=AUTH, data={**base, "lang": "vi"}).status_code == 200
    assert client.post("/api/tts", headers=AUTH, data={**base, "lang": "xx"}).status_code == 400
    assert client.post("/api/tts", headers=AUTH, data={**base, "speed": "3"}).status_code == 422
