"""Tests of the installed package. Those that speak need a GGUF file, those that clone download the encoder:

DTTS_TEST_MODEL=student-f32.gguf DTTS_TEST_ENCODER=1 pytest python/tests
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from donglaotts._hf import cache_home
from donglaotts_rs import Phonemes, RustTTS, VoiceEncoder, load_voice, save_voice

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


def recording(seconds=4.0, rate=24_000):
    """Something like a voice, the same on every machine: a gliding tone with overtones, in syllables."""
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * np.cumsum(140 + 30 * np.sin(2 * np.pi * 0.7 * t)) / rate
    tone = sum(np.sin(k * phase) / k for k in range(1, 12))
    return (0.15 * tone * np.sin(np.pi * 3 * t) ** 2).astype(np.float32)


@pytest.fixture(scope="module")
def encoder():
    if not os.environ.get("DTTS_TEST_ENCODER"):
        pytest.skip("DTTS_TEST_ENCODER is not set")
    return VoiceEncoder.from_pretrained(threads=4)


def test_encoder_matches_the_original(encoder):
    want = np.load(Path(__file__).with_name("voice_reference.npy"))  # written by tests/make_voice_reference.py
    got = encoder.encode(recording(), 24_000)
    assert got.dtype == np.float32 and got.shape == want.shape
    assert ((got - want) ** 2).sum() / (want**2).sum() < 1e-6
    # nothing but the finished file stays in the cache
    assert [p.name for p in (cache_home() / "rust").iterdir()] == ["DongLao--DongLao-TTS-v1-encoder-f16.gguf"]


def test_recordings_of_any_kind(encoder, tmp_path):
    import soundfile as sf

    wav = recording(9.0, 44_100)
    voice = encoder.encode(np.stack([wav, wav], 1), 44_100)
    assert 37 <= len(voice) <= 62  # cut at a pause between 3 and 5 s
    sf.write(tmp_path / "a.wav", np.stack([wav, wav], 1), 44_100, subtype="FLOAT")
    assert np.array_equal(encoder.encode(tmp_path / "a.wav"), voice)
    save_voice(tmp_path / "a.npy", voice)
    assert np.array_equal(load_voice(tmp_path / "a.npy"), voice)
    for bad, rate in [(wav[:4000], 44_100), (np.full(48_000, np.nan, np.float32), 24_000), (wav, None)]:
        with pytest.raises(ValueError):
            encoder.encode(bad, rate)


def test_clone_and_speak(tts, encoder):
    voice = tts.clone_voice(recording(), 24_000)
    assert np.array_equal(voice, encoder.encode(recording(), 24_000))
    assert len(tts.synthesize("Xin chào các bạn.", voice, seed=1, max_seconds=4).audio) > 0
