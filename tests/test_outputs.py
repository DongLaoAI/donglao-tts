"""Generated audio is kept on the server (store + endpoints), latents of saved voices are cached, pauses are API parameters."""

import io
import wave
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient  # noqa: E402

from donglaotts.serve.store import OutputStore  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "v1"
needs_weights = pytest.mark.skipif(
    not (WEIGHTS / "pytorch" / "student" / "model.safetensors").exists(), reason="no weights/v1"
)


def test_store_roundtrip_order_prune_and_ids(tmp_path):
    st = OutputStore(tmp_path / "o", max_items=3)
    ids = [st.save(b"RIFF" + bytes([i]), "wav", {"text": f"t{i}", "seconds": 1.0}) for i in range(5)]
    assert st.count() == 3 and [m["text"] for m in st.list()] == ["t4", "t3", "t2"]  # newest first, oldest pruned
    assert st.audio_path(ids[4]).read_bytes() == b"RIFF\x04" and st.meta(ids[0]) is None
    assert st.meta("../../etc/passwd") is None and not st.delete("../x")  # ids are validated
    assert st.delete(ids[4]) and st.count() == 2 and st.clear() == 2 and st.count() == 0


def test_store_off_when_no_directory():
    st = OutputStore(None)
    assert not st.enabled and st.save(b"x", "wav", {}) is None and st.list() == []


def _wav(seconds=4.0, sr=24000) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    pcm = (0.1 * np.sin(2 * np.pi * 180 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr), w.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    from donglaotts.serve.app import create_app

    root = tmp_path_factory.mktemp("srv")
    app = create_app(str(WEIGHTS), ["student"], device="cpu", voices_dir=str(root / "v"), outputs_dir=str(root / "o"))
    return TestClient(app), root


@needs_weights
def test_tts_is_saved_listed_downloaded_and_deleted(srv):
    c, root = srv
    r = c.post("/api/tts", data={"text": "Xin chào.", "voice": "preset:hoang-nam", "seed": 0})
    assert r.status_code == 200 and (oid := r.headers["X-Output-Id"])
    items = c.get("/api/outputs").json()
    assert items["enabled"] and items["total"] == 1 and items["items"][0]["text"] == "Xin chào."
    assert items["items"][0]["voice"] == "preset:hoang-nam" and items["items"][0]["settings"]["seed"] == 0
    assert c.get(f"/api/outputs/{oid}/audio").content == r.content  # the file is exactly what was returned
    assert c.get("/api/outputs/not-an-id/audio").status_code == 404
    assert c.delete(f"/api/outputs/{oid}").status_code == 200 and c.get("/api/outputs").json()["total"] == 0


@needs_weights
def test_pauses_are_request_parameters(srv):
    c, _ = srv
    text = "Câu thứ nhất ở đây. Câu thứ hai ở đây."
    form = {"text": text, "voice": "preset:hoang-nam", "seed": 0}
    short = float(c.post("/api/tts", data={**form, "pause_sentence_ms": 0}).headers["X-Audio-Seconds"])
    long = float(c.post("/api/tts", data={**form, "pause_sentence_ms": 1500}).headers["X-Audio-Seconds"])
    assert 1.2 < long - short < 1.8  # the sentence pause is what was asked for
    assert c.post("/api/tts", data={**form, "pause_sentence_ms": 99999}).status_code == 422
    assert "pauses_ms" in c.get("/api/info").json()


@needs_weights
def test_saved_voice_latents_are_cached_and_dropped_with_the_voice(srv):
    c, root = srv
    assert (
        c.post("/api/voices", data={"name": "cache-test"}, files={"file": ("a.wav", _wav(), "audio/wav")}).status_code
        == 200
    )
    r = c.post("/api/tts", data={"text": "Xin chào.", "voice": "cache-test", "seed": 0})
    assert r.status_code == 200 and (root / "v" / "_latents" / "cache-test.torch.npy").is_file()
    again = c.post("/api/tts", data={"text": "Xin chào.", "voice": "cache-test", "seed": 0})
    assert again.content == r.content  # same latents: same audio for the same seed
    assert c.delete("/api/voices/cache-test").status_code == 200
    assert not (root / "v" / "_latents" / "cache-test.torch.npy").exists()


def test_pause_defaults_and_overrides():
    from donglaotts.text import PAUSE_MS, check_pauses, pause_after

    assert pause_after("sentence") == PAUSE_MS["sentence"] == 400.0 and pause_after("paragraph") == 700.0
    assert (
        pause_after("sentence", None, {"sentence": 900}) == 900
        and pause_after("clause", None, {"sentence": 900}) == 220
    )
    assert pause_after("sentence", 50, {"sentence": 900}) == 50  # a flat pause_ms wins
    assert pause_after("sentence", 99999) == 5000  # clamped
    with pytest.raises(ValueError):
        check_pauses({"bogus": 1})
    with pytest.raises(ValueError):
        check_pauses({"sentence": -1})


@needs_weights
def test_server_survives_an_unusable_outputs_dir_and_never_caches_the_ui(tmp_path):
    from donglaotts.serve.app import create_app

    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where the folder should be: mkdir fails, like a read-only install folder
    c = TestClient(
        create_app(
            str(WEIGHTS), ["student"], device="cpu", voices_dir=str(tmp_path / "v"), outputs_dir=str(blocker / "o")
        )
    )
    assert c.get("/api/outputs").json() == {"enabled": False, "total": 0, "items": []}
    r = c.post("/api/tts", data={"text": "Xin chào.", "voice": "preset:hoang-nam", "seed": 0})
    assert r.status_code == 200 and "X-Output-Id" not in r.headers
    for path in ("/", "/static/app.js", "/static/app.css"):
        assert c.get(path).headers["cache-control"] == "no-cache"


@needs_weights
def test_a_failing_save_does_not_fail_the_request(srv, monkeypatch):
    c, _ = srv
    monkeypatch.setattr(OutputStore, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    r = c.post("/api/tts", data={"text": "Xin chào.", "voice": "preset:hoang-nam", "seed": 0})
    assert r.status_code == 200 and r.content[:4] == b"RIFF" and "X-Output-Id" not in r.headers


@needs_weights
def test_page_asks_for_versioned_assets(srv):
    c, _ = srv
    html = c.get("/").text
    assert "/static/app.js?v=" in html and "/static/app.css?v=" in html
    assert c.get("/static/app.js").status_code == 200  # the query string does not change what is served
