"""Polyphase sample-rate conversion in numpy, with the same filter as `scipy.signal.resample_poly` (Kaiser window, beta 5, a
low-pass at the lower Nyquist rate), so reading a reference clip at another rate needs neither SciPy nor torchaudio."""

from __future__ import annotations

import math

import numpy as np

MIN_RATE, MAX_RATE = 100, 192_000  # the filter grows with the rate: a forged WAV header must not allocate gigabytes


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """1-D signal at `sr_in` -> float32 signal at `sr_out`."""
    x = np.asarray(x, np.float32).reshape(-1)
    if int(sr_in) == int(sr_out) or len(x) == 0:
        return x
    if not (MIN_RATE <= int(sr_in) <= MAX_RATE and MIN_RATE <= int(sr_out) <= MAX_RATE):
        raise ValueError(f"sample rate must be {MIN_RATE}-{MAX_RATE} Hz, got {sr_in} -> {sr_out}")
    g = math.gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out) // g, int(sr_in) // g
    half = 10 * max(up, down)
    h = np.sinc(np.arange(-half, half + 1) / max(up, down)) * np.kaiser(2 * half + 1, 5.0)
    h *= up / h.sum()  # unit gain once the signal has been zero-stuffed by `up`
    n_out = -(-len(x) * up // down)
    # y[m] = sum_j x[j] * h[half + p + (base - j) * up]  with m * down = base * up + p
    n0 = np.arange(n_out) * down
    base, phase = n0 // up, n0 % up
    reach = half // up + 1
    d = np.arange(-reach, reach + 1)
    pad = reach + 1
    xp = np.concatenate([np.zeros(pad), x.astype(np.float64), np.zeros(pad)])
    out = np.zeros(n_out)
    for p in np.unique(phase):
        sel = phase == p
        k = half + p + d * up  # filter tap of each offset d
        ok = (k >= 0) & (k <= 2 * half)
        j = base[sel][:, None] - d[ok][None, :] + pad
        out[sel] = (xp[np.clip(j, 0, len(xp) - 1)] * h[k[ok]][None, :]).sum(1)
    return out.astype(np.float32)
