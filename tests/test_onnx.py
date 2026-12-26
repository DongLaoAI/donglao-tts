"""ONNX runtime on the released student export. Skipped without onnxruntime or weights/v1/onnx/student."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
ONNX = Path(__file__).resolve().parents[1] / "weights" / "v1" / "onnx" / "student"
pytestmark = pytest.mark.skipif(not (ONNX / "lm_step.onnx").exists(), reason="no weights/v1/onnx/student")


def test_runtime_does_not_import_torch():
    code = "import sys; from donglaotts.onnx import OnnxTTS; OnnxTTS; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_synthesis_with_a_cached_voice():
    from donglaotts.onnx import OnnxTTS

    tts = OnnxTTS(str(ONNX))
    rng = np.random.default_rng(0)
    voice = (0.5 * rng.standard_normal((1, 50, 64))).astype(np.float32)
    wav, info = tts.synthesize("Xin chào các bạn.", voice, seed=0)
    assert wav.dtype == np.float32 and len(wav) > tts.sample_rate // 4 and np.isfinite(wav).all()
    assert info["frames"] > 3
    streamed = np.concatenate(list(tts.stream("Xin chào các bạn.", voice, seed=0)))
    assert np.array_equal(streamed, wav)  # streaming equals one-shot, bit for bit


@pytest.mark.skipif(not (ONNX / "lm_batch.onnx").exists(), reason="export has no batch graph")
def test_batch_matches_single_rows():
    """Rows of different length in one batch: same frame count as the single path and the first frames equal up to float rounding
    (sampling is chaotic, so later frames drift apart slowly; that is not an error)."""
    from donglaotts.onnx import OnnxTTS
    from donglaotts.onnx.runtime import DEFAULT_EOS_COUNTDOWN

    tts = OnnxTTS(str(ONNX))
    rng = np.random.default_rng(0)
    voices = [(0.5 * rng.standard_normal((1, f, 64))).astype(np.float32) for f in (50, 62, 40)]
    texts = ["Xin chào các bạn.", "Hôm nay trời đẹp, chúng ta đi dạo nhé.", "Hello there."]
    lat: list = []
    out = tts.synthesize_batch(texts, voices, seed=7, _latents_out=lat)
    assert len(out) == 3 and all(w.dtype == np.float32 and np.isfinite(w).all() for w, _ in out)
    for i, t in enumerate(texts):
        st: dict = {}
        ref = np.stack(
            list(
                tts.iter_latents(
                    tts.frontend.encode(t),
                    voices[i],
                    0.5,
                    -4.0,
                    DEFAULT_EOS_COUNTDOWN,
                    250,
                    np.random.default_rng(7 + i),
                    None,
                    st,
                )
            )
        )
        got = lat[i]
        assert abs(len(ref) - len(got)) <= 1, (i, len(ref), len(got))
        k = min(8, len(ref), len(got))
        assert np.abs(ref[:k] - got[:k]).max() < 1e-3


def test_phonemes_bypass_g2p():
    """A Phonemes value is encoded as it is (no sea-g2p, no '.' appended, no splitting)."""
    import numpy as np

    from donglaotts.onnx.frontend import PhonemeFrontend
    from donglaotts.text import Phonemes

    fe = PhonemeFrontend.__new__(PhonemeFrontend)
    fe.symbols = ["a", "b", " ", "."]
    fe.index = {s: i for i, s in enumerate(fe.symbols)}
    fe.dropped = 0
    ids = fe.encode(Phonemes("ab a"))
    assert ids.tolist() == [[0, 1, 2, 0]]
    assert isinstance(Phonemes("x"), str) and not isinstance(np.zeros(1), Phonemes)


def test_stream_batch_equals_batch_and_ends_rows_separately():
    """The pieces of every text joined equal synthesize_batch; each text gets exactly one `last` piece; mixed lengths are fine."""
    from donglaotts.onnx import OnnxTTS

    tts = OnnxTTS(str(ONNX))
    rng = np.random.default_rng(1)
    voice = (0.5 * rng.standard_normal((1, 50, 64))).astype(np.float32)
    texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta đi dạo nhé.", "Hello there.", "Câu thứ tư."]
    full = [w for w, _ in tts.synthesize_batch(texts, voice, seed=3, max_sec=6)]
    parts, lasts = [[] for _ in texts], [0] * len(texts)
    for i, piece, last in tts.stream_batch(texts, voice, seed=3, max_sec=6, chunk_frames=2):
        parts[i].append(piece)
        lasts[i] += bool(last)
    assert lasts == [1] * len(texts)
    for p, f in zip(parts, full, strict=True):
        s = np.concatenate(p)
        assert len(s) == len(f) and np.abs(s - f).max() < 1e-4


def test_voice_encoder_alone_matches_onnx_tts_and_needs_only_three_files(tmp_path):
    """VoiceEncoder runs from a folder holding only config.json + encoder files (what from_pretrained downloads)."""
    import shutil

    import numpy as np

    from donglaotts.onnx import OnnxTTS, VoiceEncoder
    from donglaotts.onnx.encoder import FILES

    only = tmp_path / "enc_only"
    only.mkdir()
    for f in FILES:
        if (ONNX / f).exists():  # speaker.* is only in a v2 export
            shutil.copy(ONNX / f, only / f)
    t = np.arange(24000 * 4) / 24000
    clip = (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)

    v = VoiceEncoder(only).encode(clip, 24000)
    assert v.ndim == 2 and v.shape[1] == 64 and v.dtype == np.float32
    ref = OnnxTTS(ONNX).encode_voice(clip, 24000)
    assert np.allclose(v, ref[0], atol=1e-5)


def test_voice_encoder_does_not_import_torch():
    code = "import sys; from donglaotts.onnx import VoiceEncoder; VoiceEncoder; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
