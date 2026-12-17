"""Cutting a reference clip down to a voice prompt (numpy only, shared by the PyTorch and ONNX paths).

The model is trained on prompts that end where a word ends (the training cut comes from word alignments), so a prompt that is
chopped at exactly 5 s, often in the middle of a word, is out of distribution and the generated speech can pick up a strange
sound at its end. `trim_prompt` therefore ends a long clip at the quietest point (a pause between words or phrases) that still
leaves enough speech, snaps the end to the codec frame grid, and fades the last few milliseconds so that no click remains.
Leading silence is removed too (a short lead-in is kept), so the 5 s budget is spent on speech.
"""

from __future__ import annotations

import numpy as np

FADE_SEC = 0.03  # fade-out at the very end of the prompt
HOP_SEC = 0.01  # resolution of the search for a pause
SMOOTH_SEC = 0.06  # energy is averaged over this window before the quietest point is chosen
PAUSE_MARGIN_DB = 10.0  # a point counts as a pause when it is at most this far above the quietest candidate
LEAD_KEEP_SEC = 0.1  # silence kept before the first word
LEAD_DB = 30.0  # "speech" starts where the level is within this many dB of the clip's speech level
MIN_KEEP_SEC = 3.0  # a prompt longer than this is cut at a pause; shorter clips are never cut earlier than the clip end


def _frame_db(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Short-time level in dB, one value per `hop` samples (window `win`)."""
    n = max(1, 1 + (len(x) - win) // hop) if len(x) >= win else 1
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    seg = x[np.minimum(idx, len(x) - 1)]
    return 10.0 * np.log10(np.mean(seg * seg, axis=1) + 1e-10)


def find_start(wav: np.ndarray, sample_rate: int, keep_sec: float = LEAD_KEEP_SEC, max_trim_sec: float = 1.5) -> int:
    """Sample index where the speech starts, minus `keep_sec` (0 when the clip starts with speech). At most `max_trim_sec` is removed."""
    hop = max(1, int(HOP_SEC * sample_rate))
    db = _frame_db(wav[: int((max_trim_sec + 1.0) * sample_rate)], 2 * hop, hop)
    ref = np.percentile(_frame_db(wav[: int(5.0 * sample_rate)], 2 * hop, hop), 90)
    above = np.nonzero(db > ref - LEAD_DB)[0]
    if len(above) == 0:
        return 0
    start = above[0] * hop - int(keep_sec * sample_rate)
    return int(min(max(0, start), max_trim_sec * sample_rate))


def find_cut(
    wav: np.ndarray, sample_rate: int, max_sec: float = 5.0, min_sec: float = MIN_KEEP_SEC, frame_size: int = 1920
) -> int:
    """Sample index (a multiple of `frame_size`) at which to end `wav`: the quietest smoothed point in [min_sec, max_sec] that lies on
    the codec frame grid. A clip that already fits is only floored to whole frames."""
    max_n = int(max_sec * sample_rate)
    if len(wav) <= max_n:
        return len(wav) - len(wav) % frame_size
    hop = max(1, int(HOP_SEC * sample_rate))
    win = 2 * hop
    db = _frame_db(wav[: max_n + win], win, hop)
    k = max(1, int(round(SMOOTH_SEC / HOP_SEC)))
    smooth = np.convolve(db, np.ones(k) / k, mode="same")
    last = max_n - max_n % frame_size
    first = min(last, -(-int(min_sec * sample_rate) // frame_size) * frame_size)
    cand = np.arange(first, last + 1, frame_size)
    level = smooth[np.minimum(cand // hop, len(smooth) - 1)]
    # among the points within PAUSE_MARGIN_DB of the quietest (a pause), take the latest one: more speech kept
    return int(cand[np.nonzero(level <= level.min() + PAUSE_MARGIN_DB)[0][-1]])


def trim_prompt(
    wav: np.ndarray,
    sample_rate: int,
    max_sec: float = 5.0,
    frame_size: int = 1920,
    min_sec: float = MIN_KEEP_SEC,
    fade_sec: float = FADE_SEC,
) -> np.ndarray:
    """Mono float32 `wav` -> the part used as voice prompt: ended at a pause (if the clip is longer than `max_sec`), a whole number
    of codec frames, with a short fade-out. The input is not modified."""
    x = np.asarray(wav, np.float32).reshape(-1)
    x = x[find_start(x, sample_rate) :]
    n = find_cut(x, sample_rate, max_sec, min_sec, frame_size)
    y = x[:n].copy()
    f = min(len(y), int(fade_sec * sample_rate))
    if f > 1:
        y[-f:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, f))).astype(np.float32)
    return y
