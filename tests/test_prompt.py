import numpy as np

from donglaotts.prompt import find_cut, trim_prompt

SR, F = 24000, 1920


def _speech_with_pauses(seconds=8.0, pause_at=(3.6,), pause_len=0.25):
    """Loud 'speech' (noise-modulated tone) with silent gaps."""
    t = np.arange(int(seconds * SR)) / SR
    x = 0.4 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    for p in pause_at:
        x[int(p * SR) : int((p + pause_len) * SR)] = 0.0
    return x.astype(np.float32)


def test_short_clip_is_kept_and_frame_aligned():
    x = _speech_with_pauses(4.0, pause_at=())
    y = trim_prompt(x, SR)
    assert len(y) == len(x) - len(x) % F and len(y) % F == 0


def test_long_clip_is_cut_at_the_pause_not_at_5s():
    x = _speech_with_pauses(8.0, pause_at=(3.6,))
    y = trim_prompt(x, SR)
    assert len(y) % F == 0 and len(y) <= 5 * SR
    assert 3.55 * SR <= len(y) <= 3.9 * SR  # inside the gap (3.6-3.85 s), snapped to the 80 ms grid
    assert find_cut(x, SR) == len(y)


def test_no_pause_still_returns_valid_prompt():
    x = _speech_with_pauses(8.0, pause_at=())
    y = trim_prompt(x, SR)
    assert 3.0 * SR <= len(y) <= 5.0 * SR and len(y) % F == 0


def test_end_is_faded_and_input_untouched():
    x = np.full(6 * SR, 0.5, np.float32)
    ref = x.copy()
    y = trim_prompt(x, SR)
    assert np.array_equal(x, ref)
    assert abs(y[-1]) < 0.05 and abs(y[-int(0.1 * SR)]) > 0.45


def test_leading_silence_is_removed_but_a_lead_in_is_kept():
    speech = _speech_with_pauses(6.0, pause_at=())
    x = np.concatenate([np.zeros(int(0.9 * SR), np.float32), speech])
    y = trim_prompt(x, SR)
    lead = np.argmax(np.abs(y) > 0.02) / SR  # first audible sample
    assert 0.05 <= lead <= 0.2


def test_clip_that_starts_with_speech_is_not_shifted():
    x = _speech_with_pauses(4.0, pause_at=())
    assert np.allclose(trim_prompt(x, SR)[:F], x[:F])
