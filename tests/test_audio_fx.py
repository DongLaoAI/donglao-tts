import numpy as np
import pytest

from donglaotts.audio_fx import apply

SR = 24000


def _tone(hz=200.0, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _f0(y):
    spec = np.abs(np.fft.rfft(y * np.hanning(y.size)))
    return np.argmax(spec) * SR / y.size


def test_identity_is_a_copy():
    x = _tone()
    y = apply(x, SR)
    assert y is not x and np.array_equal(x, y)


@pytest.mark.parametrize("speed", [0.5, 0.75, 1.5, 2.0])
def test_speed_changes_length_not_pitch(speed):
    y = apply(_tone(), SR, speed=speed)
    assert abs(y.size - round(2 * SR / speed)) <= 1
    assert abs(_f0(y) - 200.0) < 2.0


@pytest.mark.parametrize("st", [-5.0, 3.0, 7.0])
def test_pitch_changes_pitch_not_length(st):
    y = apply(_tone(), SR, pitch=st)
    assert y.size == 2 * SR
    assert abs(_f0(y) - 200.0 * 2 ** (st / 12)) < 3.0


def test_volume_gain_and_peak_limit():
    x = _tone()
    assert np.allclose(apply(x, SR, volume=0.5), x * 0.5)
    assert np.max(np.abs(apply(x, SR, volume=2.0))) <= 0.99 + 1e-6


def test_ranges_are_checked():
    with pytest.raises(ValueError):
        apply(_tone(), SR, speed=3.0)
    with pytest.raises(ValueError):
        apply(_tone(), SR, pitch=13)
    with pytest.raises(ValueError):
        apply(_tone(), SR, volume=-1)
