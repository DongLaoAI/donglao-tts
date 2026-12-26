"""Voice-prompt encoder alone (ONNX Runtime, no PyTorch): `VoiceEncoder`.

The GGUF/C++ runtime takes a voice prompt (`voice.npy`, [frames, 64]) but does not contain the encoder that makes it from a recording. This class
runs that encoder on its own and downloads only the three files it needs (config.json, encoder.onnx, encoder.weights: about 312 MiB) from the
ONNX repo, not the whole release.

    from donglaotts.onnx import VoiceEncoder
    enc = VoiceEncoder.from_pretrained("DongLao/DongLao-TTS-v1-onnx")      # or a local ONNX folder
    voice = enc.encode("my_voice.wav")                                      # float32 [frames, 64]
    enc.save_voice("my_voice.npy", voice)

Needs `pip install "donglaotts[onnx]"`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from donglaotts.prompt import trim_prompt
from donglaotts.resample import resample

FILES = ["config.json", "encoder.onnx", "encoder.weights", "speaker.onnx", "speaker.weights"]  # speaker: v2


def prepare_reference(
    audio: str | Path | np.ndarray, sample_rate: int | None, target_rate: int, max_sec: float, frame_size: int
) -> np.ndarray:
    """A reference clip -> mono float32 at `target_rate`, ended at a pause (at most `max_sec`), a whole number of codec frames."""
    if isinstance(audio, (str, Path)):
        w, sr = sf.read(str(audio), dtype="float32", always_2d=True)
        w = w.mean(1)
    else:
        w, sr = np.asarray(audio, np.float32).reshape(-1), sample_rate or target_rate
    if sr != target_rate:
        w = resample(w, int(sr), target_rate)
    w = trim_prompt(w, target_rate, max_sec, frame_size)
    if len(w) < frame_size:
        raise ValueError("reference clip shorter than one frame (80 ms)")
    return w


class VoiceEncoder:
    def __init__(self, model_dir: str | Path, threads: int = 4):
        self.dir = Path(model_dir)
        cfg = json.loads((self.dir / "config.json").read_text())
        self.sample_rate, self.frame_size = cfg["sample_rate"], cfg["frame_size"]
        self.max_sec = float(cfg["max_voice_prompt_sec"])
        self.speaker_voice = bool(cfg.get("speaker_dim"))  # v2: the voice starts with the speaker embedding
        self.threads = threads
        self._session: ort.InferenceSession | None = None

    @classmethod
    def from_pretrained(
        cls, source: str | Path = "weights/v1/onnx/student", revision: str | None = None, **kwargs
    ) -> VoiceEncoder:
        """A local ONNX folder, or the Hugging Face repo `OWNER/DongLao-TTS-v1-onnx`: only the encoder files are downloaded."""
        path = Path(source)
        if not path.is_dir():
            from donglaotts._hf import snapshot_download

            path = Path(snapshot_download(repo_id=str(source), revision=revision, allow_patterns=FILES))
        return cls(path, **kwargs)

    def encode(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """Voice prompt latents float32 [frames, 64] of a clip (wav/flac/ogg path, or a mono array plus `sample_rate`)."""
        w = prepare_reference(audio, sample_rate, self.sample_rate, self.max_sec, self.frame_size)
        if self._session is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = self.threads, 1
            so.log_severity_level = 3
            self._session = ort.InferenceSession(str(self.dir / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
        out = self._session.run(None, {"wave": w[None, None]})[0].astype(np.float32)
        out = out.reshape(-1, out.shape[-1])
        if self.speaker_voice:
            from donglaottsv2.onnx_speaker import embed_reference
            from donglaottsv2.voice import pack_voice

            session = ort.InferenceSession(str(self.dir / "speaker.onnx"), providers=["CPUExecutionProvider"])
            out = pack_voice(embed_reference(session, audio, sample_rate, self.sample_rate), out)
        return np.ascontiguousarray(out)

    def release(self) -> None:
        """Free the encoder (about 300 MB) when it is no longer needed."""
        self._session = None

    @staticmethod
    def save_voice(path: str | Path, voice: np.ndarray) -> None:
        """[frames, 64] float32: the file format of the C++ runtime, `OnnxTTS` and `DongLaoTTS`."""
        np.save(str(path), np.ascontiguousarray(np.asarray(voice, np.float32).reshape(-1, voice.shape[-1])))
