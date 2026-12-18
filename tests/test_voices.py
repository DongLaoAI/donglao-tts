"""The packaged built-in voices are consistent: every entry has latents + a preview clip, ids are unique, and a voice is used by its id alone."""

import json

import numpy as np
import pytest

from donglaotts import voices

pytestmark = pytest.mark.skipif(not voices.voices(), reason="no built-in voices packaged")


def test_voices_are_complete_and_unique():
    vs = voices.voices()
    assert len(vs) >= 100
    assert len({v["id"] for v in vs}) == len(vs) and len({v["name"] for v in vs}) == len(vs)
    assert {v["gender"] for v in vs} == {"female", "male"} and {v["lang"] for v in vs} == {"vi", "en"}
    assert voices.DEFAULT_VOICE in voices.voice_ids()
    with np.load(voices.DIR / "voices.npz") as z:
        assert set(z.files) == set(voices.voice_ids())
    for v in vs:
        assert set(v) == {"id", "name", "gender", "lang", "region", "desc"} and v["region"] in voices.REGIONS
        assert v["id"].replace("-", "").isalnum() and v["id"] == v["id"].lower()
    for v in vs[:: max(1, len(vs) // 40)]:
        x = voices.load_builtin(v["id"])
        assert x.ndim == 2 and x.shape[1] == 64 and 30 <= x.shape[0] <= 70 and np.isfinite(x).all()
        assert voices.audio_path(v["id"]).stat().st_size > 1000
    json.dumps(vs)  # serialisable


def test_no_trace_of_the_old_library():
    ids = set(voices.voice_ids())
    assert not {"hoang-nam", "nhu-ai", "lan-anh"} & ids
    assert not list(voices.DIR.glob("*.flac")) and not list(voices.DIR.glob("*.npy"))
    assert "age" not in voices.voices()[0] and "source" not in voices.voices()[0]


def test_overrides_and_loaders(tmp_path, monkeypatch):
    first = voices.voice_ids()[0]
    assert voices.voices({first: "nam"})[0]["region"] == "nam"
    with pytest.raises(KeyError, match="id of a built-in voice"):
        voices.load_builtin("khong-co")
    from donglaotts.onnx import OnnxTTS

    for spec in (first, f"preset:{first}"):  # the old "preset:" form still works
        v = OnnxTTS.load_voice(spec)
        assert v.shape[0] == 1 and v.shape[2] == 64
    with pytest.raises(KeyError):
        OnnxTTS.load_voice("khong-co")
    torch = pytest.importorskip("torch")
    from donglaotts import DongLaoTTS

    t = DongLaoTTS.load_voice(first)
    assert isinstance(t, torch.Tensor) and t.shape[1] == 64
    # a file with that name in the current folder wins over the built-in id
    monkeypatch.chdir(tmp_path)
    with open(first, "wb") as f:  # a file named exactly like the id (no .npy suffix)
        np.save(f, np.zeros((10, 64), np.float32))
    assert DongLaoTTS.load_voice(first).shape == (10, 64)
