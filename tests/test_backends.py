"""Model discovery and on-demand download of the web server (no network, no model loaded)."""

from pathlib import Path

from donglaotts.serve import backends


def test_local_folder_is_used_as_is(tmp_path):
    assert backends.resolve(str(tmp_path)) == (tmp_path, None)
    assert backends.available(tmp_path) == []  # nothing on disk, nothing offered


def test_repo_id_is_cached_per_repo_and_offers_every_model(tmp_path, monkeypatch):
    monkeypatch.setenv("DONGLAOTTS_HOME", str(tmp_path))
    release, remote = backends.resolve("Owner/DongLao-TTS-v1")
    assert remote == "Owner/DongLao-TTS-v1" and release == tmp_path / "Owner--DongLao-TTS-v1"
    ids = backends.available(release, remote)
    assert ids[:3] == ["student", "teacher", "onnx"]


def test_fetch_downloads_only_the_format_of_the_model(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "donglaotts.hub.download_release",
        lambda base, out, formats, variants=None, **kw: calls.append((formats, variants)),
    )
    for m in ("onnx", "gguf-q8_0", "teacher"):
        backends.fetch(Path(tmp_path), "Owner/B", m)
    assert calls == [(["onnx"], None), (["q8_0-gguf"], None), (["pytorch"], ["teacher"])]
    calls.clear()
    backends.fetch(Path(tmp_path), None, "onnx")  # a local folder: never downloads
    assert calls == []


def test_model_labels_follow_release_version(tmp_path):
    assert backends.model_labels(tmp_path / "v1")["gguf-f16"] == "DongLao-TTS-v1-student-GGUF16"
    assert backends.model_labels(tmp_path / "v2")["teacher"] == "DongLao-TTS-v2-teacher-PyTorch"
    remote = backends.model_labels(tmp_path, "org/DongLao-TTS-v2.1")
    assert remote["onnx"] == "DongLao-TTS-v2.1-student-ONNX"
    assert set(remote) == set(backends.ALL_MODELS)
