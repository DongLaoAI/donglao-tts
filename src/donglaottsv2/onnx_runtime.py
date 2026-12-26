"""`OnnxTTS` for a v2 export. `OnnxTTS("weights/v2/onnx/student")` returns this class by itself (numpy + onnxruntime only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from donglaotts.onnx.runtime import OnnxTTS
from donglaottsv2.onnx_speaker import embed_reference
from donglaottsv2.voice import SPEAKER_DIM, SPEAKER_ROWS, check_voice, pack_voice


class OnnxTTSv2(OnnxTTS):
    speaker_voice = True
    default_seed = 42

    def _head_feeds(self, voices: list[np.ndarray]) -> dict[str, np.ndarray]:
        rows = []
        for voice in voices:
            voice = np.asarray(voice, np.float32).reshape(-1, self.ldim)
            check_voice(voice)
            rows.append(voice[:SPEAKER_ROWS].reshape(SPEAKER_DIM))
        return {"spk": np.stack(rows)}

    def encode_voice(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """A v2 voice [1, 4 + F, 64]: speaker embedding of the whole clip + prompt latents of its first 5 s."""
        latents = super().encode_voice(audio, sample_rate)
        session = self._session("speaker.onnx", self.threads)
        speaker = embed_reference(session, audio, sample_rate, self.sample_rate)
        return pack_voice(speaker, latents[0])[None]

    @staticmethod
    def load_voice(path: str | Path) -> np.ndarray:
        """A built-in voice by its id, or a saved v2 voice file (.npy)."""
        from donglaotts.voices import builtin_id, load_builtin

        voice_id = builtin_id(path)
        if voice_id is not None:
            voice = load_builtin(voice_id, speaker=True)
        else:
            if not Path(path).exists():
                load_builtin(str(path))  # raises KeyError that explains what can be given
            voice = np.load(str(path)).astype(np.float32)
            voice = voice.reshape(-1, voice.shape[-1])
            check_voice(voice)
        return np.ascontiguousarray(voice[None])
