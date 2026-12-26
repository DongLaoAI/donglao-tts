"""48 kHz output (DongLao-AudioSR bandwidth extension). The model is looked up in $DONGLAOTTS_AUDIOSR or hf_release/."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("scipy")

from donglaotts import superres  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = next(
    (
        p
        for p in (os.environ.get("DONGLAOTTS_AUDIOSR"), ROOT / "hf_release" / "DongLao-AudioSR-v1-onnx")
        if p and (Path(p) / "lava_bb.onnx").is_file()
    ),
    None,
)
needs_model = pytest.mark.skipif(MODEL is None, reason="DongLao-AudioSR model folder not available")


def _speechlike(sr, seconds=1.0):
    t = np.arange(int(sr * seconds)) / sr
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


@needs_model
@pytest.mark.parametrize("sr", superres.SUPPORTED_SAMPLE_RATES)
def test_every_input_rate_gives_48k(sr):
    x = _speechlike(sr)
    y = superres.load(MODEL).upsample(x, sr)
    assert y.dtype == np.float32 and len(y) == len(x) * (48000 // sr) and np.isfinite(y).all()
    # the input band is kept: the low frequencies are (almost) unchanged
    lo = np.fft.rfft(y)[:1000]  # 1 s of audio: one bin per Hz
    assert abs(lo).argmax() == 180


@needs_model
def test_rejects_bad_input():
    m = superres.load(MODEL)
    with pytest.raises(ValueError, match="sample_rate"):
        m.upsample(np.zeros(100, np.float32), 22050)
    with pytest.raises(ValueError, match="NaN"):
        m.upsample(np.full(100, np.nan, np.float32), 24000)
    with pytest.raises(ValueError, match="mono"):
        m.upsample(np.zeros((2, 100), np.float32), 24000)
    assert len(m.upsample(np.zeros(0, np.float32), 24000)) == 0


def test_missing_folder_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        superres.model_dir(tmp_path)
