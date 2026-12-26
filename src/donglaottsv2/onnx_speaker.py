"""Speaker embedding with ONNX Runtime (no PyTorch): speaker.onnx of a v2 export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from donglaotts.resample import resample

SPEAKER_SAMPLE_RATE = 16000
MAX_SPEAKER_SEC = 30.0


def embed_reference(session, audio: str | Path | np.ndarray, sample_rate: int | None, default_rate: int) -> np.ndarray:
    """A reference clip (the whole of it, up to 30 s) -> speaker embedding [256]."""
    if isinstance(audio, (str, Path)):
        wav, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        wav = wav.mean(1)
    else:
        wav, sr = np.asarray(audio, np.float32).reshape(-1), sample_rate or default_rate
    wav = resample(wav[: int(MAX_SPEAKER_SEC * sr)], int(sr), SPEAKER_SAMPLE_RATE)
    return session.run(None, {"wave16k": wav[None]})[0][0].astype(np.float32)
