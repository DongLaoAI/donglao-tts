"""Post-processing of generated audio: speed, pitch and volume (numpy only, no PyTorch).

The model itself has no speed or pitch control, so these act on the waveform after synthesis:
- speed: WSOLA time stretching, the pitch stays the same;
- pitch: WSOLA stretch by the pitch factor, then resampling back to the stretched length, so the duration stays the same;
- volume: a gain, with a peak limit so that a gain above 1 never clips.
Large changes (speed far from 1, pitch beyond a few semitones) sound processed; keep them moderate.
"""

from __future__ import annotations

import numpy as np

SPEED_RANGE = (0.5, 2.0)
PITCH_RANGE = (-12.0, 12.0)  # semitones
VOLUME_RANGE = (0.0, 2.0)
PEAK = 0.99


def _wsola(x: np.ndarray, rate: float, sample_rate: int) -> np.ndarray:
    """Time-stretch `x` by `rate` (>1 faster, shorter) keeping the pitch, by waveform-similarity overlap-add."""
    if abs(rate - 1.0) < 1e-6 or x.size == 0:
        return x.astype(np.float32, copy=True)
    win = max(256, int(round(0.040 * sample_rate)) // 2 * 2)  # 40 ms, even
    hop = win // 2  # output hop: a periodic Hann at 50% overlap sums to 1
    tol = win // 4  # search range around the nominal input position
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)).astype(np.float32)
    n_out = int(round(x.size / rate))
    n_frames = n_out // hop + 1
    pad = np.zeros(win + 2 * tol, np.float32)
    xp = np.concatenate([pad, x.astype(np.float32), pad, pad])
    base = pad.size  # index of x[0] inside xp
    out = np.zeros(n_frames * hop + win, np.float32)
    prev = base  # start of the previous chosen input frame
    for k in range(n_frames):
        nominal = base + int(round(k * hop * rate))
        if k == 0:
            pos = nominal
        else:
            target = xp[prev + hop : prev + hop + win]  # natural continuation of the previous frame
            lo = max(0, nominal - tol)
            seg = xp[lo : nominal + tol + win]
            if np.dot(target, target) < 1e-10:
                pos = nominal
            else:
                corr = np.correlate(seg, target, mode="valid")
                pos = lo + int(np.argmax(corr))
        out[k * hop : k * hop + win] += xp[pos : pos + win] * window
        prev = pos
    return out[:n_out]


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    """Linear resampling of `x` to exactly `n` samples."""
    if n == x.size or x.size < 2:
        return x
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


def apply(
    audio: np.ndarray, sample_rate: int, speed: float = 1.0, pitch: float = 0.0, volume: float = 1.0
) -> np.ndarray:
    """Return `audio` (mono float) changed in speed (x), pitch (semitones) and volume (gain). Identity values return a copy."""
    if not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise ValueError(f"speed must be in {SPEED_RANGE}")
    if not PITCH_RANGE[0] <= pitch <= PITCH_RANGE[1]:
        raise ValueError(f"pitch must be in {PITCH_RANGE} semitones")
    if not VOLUME_RANGE[0] <= volume <= VOLUME_RANGE[1]:
        raise ValueError(f"volume must be in {VOLUME_RANGE}")
    y = np.asarray(audio, np.float32).reshape(-1)
    factor = 2.0 ** (pitch / 12.0)
    if abs(speed - 1.0) > 1e-6 or abs(factor - 1.0) > 1e-6:
        target = int(round(y.size / speed))
        # stretch so that resampling by `factor` lands on the target length: the pitch moves by `factor`, the tempo by `speed`
        y = _wsola(y, speed / factor, sample_rate)
        y = _resample(y, target)
    if volume != 1.0:
        y = y * np.float32(volume)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > PEAK:
        y = y * np.float32(PEAK / peak)
    return y.astype(np.float32, copy=False)
