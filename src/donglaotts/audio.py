"""Small waveform helpers."""

import math

import torch


def fade_in(audio: torch.Tensor, sample_rate: int = 24000, duration_ms: float = 20.0) -> torch.Tensor:
    """Cosine fade-in of the first `duration_ms` (hides the codec decoder's cold start)."""
    n = min(int(sample_rate * duration_ms / 1000), audio.shape[-1])
    if n <= 1:
        return audio
    t = torch.arange(n, device=audio.device, dtype=audio.dtype) / n
    audio = audio.clone()
    audio[..., :n] *= 0.5 - 0.5 * torch.cos(math.pi * t)
    return audio


def fade_out(audio: torch.Tensor, sample_rate: int = 24000, duration_ms: float = 40.0) -> torch.Tensor:
    n = min(int(sample_rate * duration_ms / 1000), audio.shape[-1])
    if n <= 1:
        return audio
    audio = audio.clone()
    audio[..., -n:] *= 0.5 * (1 + torch.cos(torch.linspace(0, math.pi, n, device=audio.device, dtype=audio.dtype)))
    return audio
