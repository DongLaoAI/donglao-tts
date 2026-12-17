"""The packaged preset voices are consistent: every entry has latents + a reference clip, names are unique, the loaders accept `preset:<id>`."""

import json

import numpy as np
import pytest

from donglaotts import voices

pytestmark = pytest.mark.skipif(not voices.presets(), reason="no preset voices packaged")


def test_presets_are_complete_and_unique():
    ps = voices.presets()
    assert len(ps) >= 10
    assert len({p["id"] for p in ps}) == len(ps) and len({p["name"] for p in ps}) == len(ps)
    assert {p["gender"] for p in ps} == {"female", "male"}
    for p in ps:
        assert p["region"] in voices.REGIONS
        v = voices.load_preset(p["id"])
        assert v.ndim == 2 and v.shape[1] == 64 and 40 <= v.shape[0] <= 70 and np.isfinite(v).all()
        assert voices.preset_audio_path(p["id"]).exists()
    json.dumps(ps)  # serialisable


def test_overrides_and_loaders():
    first = voices.presets()[0]["id"]
    assert voices.presets({first: "nam"})[0]["region"] == "nam"
    with pytest.raises(KeyError):
        voices.load_preset("khong-co")
    from donglaotts.onnx import OnnxTTS

    v = OnnxTTS.load_voice(f"preset:{first}")
    assert v.shape[0] == 1 and v.shape[2] == 64
    torch = pytest.importorskip("torch")
    from donglaotts import DongLaoTTS

    t = DongLaoTTS.load_voice(f"preset:{first}")
    assert isinstance(t, torch.Tensor) and t.shape[1] == 64
