"""Batched synthesis returns one finished utterance per text. Needs weights/v1 (skipped otherwise)."""

from pathlib import Path

import pytest
import torch

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "v1"
pytestmark = pytest.mark.skipif(
    not (WEIGHTS / "pytorch" / "student" / "model.safetensors").exists(), reason="no weights/v1"
)


def test_batch_returns_one_utterance_per_text():
    from donglaotts import DongLaoTTS

    tts = DongLaoTTS.from_pretrained(str(WEIGHTS), device="cpu")
    voice = 0.5 * torch.randn(50, 64)
    texts = ["Xin chào các bạn.", "Hôm nay trời đẹp quá, chúng ta cùng đi dạo nhé."]
    outs = tts.synthesize_batch(texts, voice, seed=0, max_seconds=8)
    # a random prompt is not a real voice: EOS may not fire, so only the contract is checked here
    assert len(outs) == 2 and all(
        o.seconds > 0.5 and len(o.audio) > 0 and o.audio.dtype.name == "float32" for o in outs
    )
    with pytest.raises(ValueError):
        tts.synthesize_batch(texts, [voice], seed=0)


def test_stream_batch_equals_batch_and_short_rows_finish_first():
    import numpy as np

    from donglaotts import DongLaoTTS

    ref = Path(__file__).resolve().parents[1] / "hf" / "samples" / "vi" / "ref_1.wav"
    if not ref.exists():
        pytest.skip("no reference clip")
    tts = DongLaoTTS.from_pretrained(str(WEIGHTS), device="cpu")
    voice = tts.encode_voice(ref)
    texts = ["Vâng.", "Hôm nay trời đẹp, chúng ta cùng đi dạo công viên nhé, rồi ghé quán cà phê quen thuộc."]
    full = [o.audio for o in tts.synthesize_batch(texts, voice, seed=0)]
    parts, order = [[], []], []
    for i, piece, last in tts.stream_batch(texts, voice, seed=0, chunk_frames=2):
        parts[i].append(piece)
        if last:
            order.append(i)
    assert order == [0, 1], "the short text must finish before the long one"
    for p, f in zip(parts, full, strict=True):
        s = np.concatenate(p)
        assert len(s) == len(f) and float(np.abs(s - f).max()) < 1e-4
    one = np.concatenate(list(tts.stream(texts[0], voice, seed=0)))
    assert len(one) == len(tts.synthesize(texts[0], voice, seed=0).audio)
