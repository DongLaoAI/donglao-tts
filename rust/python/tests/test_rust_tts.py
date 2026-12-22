"""Tests of the installed package. Those that speak need a GGUF file:  DTTS_TEST_MODEL=student-f32.gguf pytest python/tests"""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
from donglaotts_rs import Phonemes, RustTTS, load_voice

MODEL = os.environ.get("DTTS_TEST_MODEL")
TEXT = "Xin chào các bạn. Hôm nay là ngày 22/12/2026, trời đẹp lắm!"


@pytest.fixture(scope="module")
def tts():
    if not MODEL:
        pytest.skip("DTTS_TEST_MODEL is not set")
    return RustTTS(MODEL, threads=4)


def test_voices(tmp_path):
    voice = load_voice("bich-tinh")
    assert voice.dtype == np.float32 and voice.shape[1] == 64
    np.save(tmp_path / "me.npy", voice)
    assert np.array_equal(load_voice(tmp_path / "me.npy"), voice)
    assert np.array_equal(load_voice(voice[None]), voice)
    with pytest.raises(KeyError):
        load_voice("no-such-voice")
    with pytest.raises(ValueError):
        load_voice(np.zeros((10, 32)))


def test_bad_model_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        RustTTS(tmp_path / "none.gguf")
    (tmp_path / "bad.gguf").write_bytes(b"GGUF\x03\0\0\0" + b"\xff" * 64)
    with pytest.raises(ValueError):
        RustTTS(tmp_path / "bad.gguf")


def test_import_needs_no_torch_or_onnxruntime():
    code = "import sys, donglaotts_rs; sys.exit(any(m in sys.modules for m in ('torch', 'onnxruntime')))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_synthesize(tts, tmp_path):
    out = tts.synthesize(TEXT, seed=1)
    assert out.audio.dtype == np.float32 and out.chunks == 2 and out.eos_fired
    assert 2 < out.duration < 12 and 0.05 < np.abs(out.audio).max() <= 1
    assert np.array_equal(out.audio, tts.synthesize(TEXT, seed=1).audio)
    assert not np.array_equal(out.audio, tts.synthesize(TEXT, seed=2).audio)
    out.save(tmp_path / "a.wav")
    assert (tmp_path / "a.wav").stat().st_size == 44 + 2 * len(out.audio)


def test_stream_is_the_same_speech(tts):
    whole = tts.synthesize(TEXT, seed=1).audio
    pieces = list(tts.stream(TEXT, seed=1))
    joined = np.concatenate(pieces)
    assert len(pieces) > 5 and len(joined) == len(whole)
    # sentences spoken together add numbers in another order than one alone, and the difference grows from frame to frame
    assert np.corrcoef(joined, whole)[0, 1] > 0.99


def test_batch_keeps_the_order_and_the_voices(tts):
    texts = ["Một hai ba bốn năm sáu bảy.", TEXT, Phonemes("sˈin tʃˈaː2w.")]
    out = tts.synthesize_batch(texts, ["bich-tinh", load_voice("bich-tinh"), "bich-tinh"], seed=3, batch_size=2)
    assert [o.chunks for o in out] == [1, 2, 1]
    for text, o in zip(texts, out):
        assert len(tts.synthesize(text, seed=3).audio) == len(o.audio)
    assert tts.synthesize_batch([]) == []


def test_pauses(tts):
    long, short = (tts.synthesize(TEXT, seed=1, pause_ms=ms).audio for ms in (500, 0))
    assert len(long) - len(short) == 12_000


def test_bad_arguments(tts):
    for text, options in [
        ("", {}),
        ("a", {"temperature": -1.0}),
        ("a", {"max_seconds": 0.0}),
        ("a", {"pauses": {"x": 1}}),
        (Phonemes("☃"), {}),
        (Phonemes("a" * 2000), {}),
    ]:
        with pytest.raises(ValueError):
            tts.synthesize(text, **options)
        with pytest.raises(ValueError):
            list(tts.stream(text, **options))


def test_leaving_a_stream_early_stops_it(tts):
    text = " ".join(["một hai ba bốn năm sáu bảy tám"] * 5) + "."
    stream = tts.stream(text, seed=0)
    assert len(next(stream)) > 0
    stream.close()
    time.sleep(0.3)
    before = time.process_time()
    time.sleep(0.3)
    assert time.process_time() - before < 0.1


def test_several_threads_share_one_object(tts):
    alone = tts.synthesize(TEXT, seed=5).audio
    out = [None] * 4

    def work(i):
        out[i] = tts.synthesize(TEXT, seed=5).audio

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(np.array_equal(a, alone) for a in out)
