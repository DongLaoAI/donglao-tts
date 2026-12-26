"""The voice format of DongLao-TTS v2: ONE float32 array [SPEAKER_ROWS + T, 64].

    rows 0..3   speaker embedding (256 values, unit L2 norm) of the whole reference clip
    rows 4..    codec latents of the voice prompt (up to 5 s), the same latents v1 uses

One array, so voice files (.npy), the built-in library and the C/C++/Rust APIs keep the shape they have in v1. The unit norm
of the embedding tells a v2 voice from a v1 voice (codec latents have a much larger norm), so a mix-up fails loudly.
numpy only: shared by the PyTorch and ONNX paths.
"""

from __future__ import annotations

import numpy as np

SPEAKER_DIM = 256
LATENT_DIM = 64
SPEAKER_ROWS = SPEAKER_DIM // LATENT_DIM
NORM_TOLERANCE = 0.02


def pack_voice(speaker: np.ndarray, latents: np.ndarray) -> np.ndarray:
    """(speaker [256], latents [T, 64]) -> voice [4 + T, 64]."""
    speaker = np.asarray(speaker, np.float32).reshape(SPEAKER_DIM)
    latents = np.asarray(latents, np.float32).reshape(-1, LATENT_DIM)
    speaker = speaker / max(float(np.linalg.norm(speaker)), 1e-12)
    return np.concatenate([speaker.reshape(SPEAKER_ROWS, LATENT_DIM), latents])


def check_voice(voice) -> None:
    """Raise ValueError unless `voice` (numpy array or torch tensor) is a v2 voice."""
    if voice.ndim != 2 or voice.shape[1] != LATENT_DIM or voice.shape[0] <= SPEAKER_ROWS:
        raise ValueError(f"a v2 voice has shape [{SPEAKER_ROWS} + frames, {LATENT_DIM}], got {tuple(voice.shape)}")
    norm = float((voice[:SPEAKER_ROWS] ** 2).sum()) ** 0.5
    if abs(norm - 1.0) > NORM_TOLERANCE:
        raise ValueError(
            "this is not a DongLao-TTS v2 voice (no speaker embedding; a voice saved by v1?). "
            "Encode the reference audio again with the v2 model."
        )


def split_voice(voice):
    """voice [4 + T, 64] -> (speaker [256], latents [T, 64]); works on numpy arrays and torch tensors."""
    check_voice(voice)
    return voice[:SPEAKER_ROWS].reshape(SPEAKER_DIM), voice[SPEAKER_ROWS:]
