"""DongLao-TTS on the CPU with the Rust runtime (GGUF weights), without PyTorch or ONNX Runtime.

    from donglaotts_rs import RustTTS
    tts = RustTTS.from_pretrained()                       # downloads the f16 model once (77 MiB)
    tts.synthesize("Xin chào các bạn.", "bich-tinh").save("hello.wav")
    for piece in tts.stream("Xin chào các bạn."): ...     # float32 pieces, 24 kHz, while the text is being spoken

Text, voices and the pronunciation dictionary work as in `donglaotts`.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from donglaotts.hub import repo_id, snapshot_download
from donglaotts.text import Phonemes, check_pauses, pause_after, phonemize, split_chunks
from donglaotts.voices import DEFAULT_VOICE, builtin_id, load_builtin

from ._core import Engine

__all__ = ["SAMPLE_RATE", "Phonemes", "RustTTS", "Synthesis", "load_voice"]

SAMPLE_RATE = 24_000

Voice = str | Path | np.ndarray


@dataclass
class Synthesis:
    audio: np.ndarray  # float32 mono in [-1, 1]
    eos_fired: bool  # False: an utterance hit max_seconds without the model ending it (often a sign of bad text)
    chunks: int = 1
    sample_rate: int = SAMPLE_RATE

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate

    def save(self, path: str | Path) -> None:
        """Write a 16-bit PCM wav."""
        import soundfile as sf

        sf.write(str(path), self.audio, self.sample_rate, subtype="PCM_16")


def load_voice(voice: Voice) -> np.ndarray:
    """[frames, 64] float32 latents of a built-in voice id, a `.npy` file (`DongLaoTTS.save_voice`) or an array."""
    if isinstance(voice, (str, Path)):
        builtin = builtin_id(voice)
        if builtin is None and not Path(voice).exists():
            builtin = str(voice)  # raises KeyError with the list of voices
        voice = load_builtin(builtin) if builtin is not None else np.load(voice)
    voice = np.asarray(voice, np.float32)
    if voice.ndim == 3 and voice.shape[0] == 1:
        voice = voice[0]
    if voice.ndim != 2 or voice.shape[1] != 64:
        raise ValueError(f"a voice has the shape [frames, 64], got {voice.shape}")
    return voice


def _chunks(text: str, max_chars: int) -> list[tuple[str, str]]:
    """(phonemes, boundary) of each sentence; a `Phonemes` value is one utterance."""
    if isinstance(text, Phonemes):
        return [(text, "paragraph")]
    out = []
    for chunk, boundary in split_chunks(text, max_chars):
        chunk = chunk.strip()
        phonemes = phonemize(chunk if chunk[-1] in ".!?…\"'" else chunk + ".")
        if phonemes:
            out.append((phonemes, boundary))
    if not out:
        raise ValueError("nothing to say: the text is empty")
    return out


class RustTTS:
    """`model`: a student GGUF file. `threads`: CPU threads in total (default: 4, or fewer on a smaller machine).
    One object can be used from several threads; they share the CPU threads."""

    def __init__(self, model: str | Path, threads: int | None = None):
        if not Path(model).is_file():
            raise FileNotFoundError(f"no GGUF file at {model}")
        self.sample_rate = SAMPLE_RATE
        self._engine = Engine(model, max(1, threads if threads is not None else min(4, os.cpu_count() or 1)))

    @classmethod
    def from_pretrained(
        cls, repo: str = "DongLao/DongLao-TTS-v1", precision: str = "f16", threads: int | None = None
    ) -> RustTTS:
        """Download (once) and load a released model. precision: "f16" (recommended), "q8_0" (smallest) or "f32"."""
        folder = snapshot_download(repo_id(repo, f"{precision}-gguf"), allow_patterns=["*.gguf"])
        return cls(next(Path(folder).glob("*.gguf")), threads)

    def synthesize(self, text: str, voice: Voice = DEFAULT_VOICE, **options) -> Synthesis:
        """Text of any length -> speech. The options are those of `synthesize_batch`."""
        return self.synthesize_batch([text], voice, **options)[0]

    def synthesize_batch(
        self,
        texts: Sequence[str],
        voice: Voice | Sequence[Voice] = DEFAULT_VOICE,
        *,
        batch_size: int = 8,
        seed: int | None = None,
        temperature: float | None = None,
        eos_threshold: float | None = None,
        max_seconds: float | None = None,
        pause_ms: float | None = None,
        pauses: dict[str, float] | None = None,
        max_chars: int = 180,
    ) -> list[Synthesis]:
        """Many texts, with one voice or one per text. Each text is split into sentences, and up to `batch_size` sentences are
        spoken together: more audio per second than one after the other. `pause_ms` / `pauses` set the silence between sentences
        as in `DongLaoTTS.synthesize`; `max_seconds` limits one sentence. The same `seed` gives the same audio."""
        pauses = check_pauses(pauses)
        many = isinstance(voice, Sequence) and not isinstance(voice, str)
        voices = [load_voice(v) for v in voice] if many else [load_voice(voice)] * len(texts)
        if len(voices) != len(texts):
            raise ValueError(f"{len(texts)} texts but {len(voices)} voices")
        seed = random.getrandbits(32) if seed is None else seed
        split = [_chunks(text, max_chars) for text in texts]
        items = [(p, v, seed + i) for chunks, v in zip(split, voices) for i, (p, _) in enumerate(chunks)]
        spoken = iter(self._engine.batch(items, batch_size, temperature, eos_threshold, max_seconds))
        out = []
        for chunks in split:
            audio, finished = [], True
            for i, (_, boundary) in enumerate(chunks):
                piece, stats = next(spoken)
                finished &= stats.finished
                audio.append(piece)
                if i + 1 < len(chunks):
                    audio.append(_silence(boundary, pause_ms, pauses))
            out.append(Synthesis(np.concatenate(audio), finished, len(chunks)))
        return out

    def stream(
        self,
        text: str,
        voice: Voice = DEFAULT_VOICE,
        *,
        seed: int | None = None,
        temperature: float | None = None,
        eos_threshold: float | None = None,
        max_seconds: float | None = None,
        pause_ms: float | None = None,
        pauses: dict[str, float] | None = None,
        max_chars: int = 180,
        chunk_frames: int = 4,
    ) -> Iterator[np.ndarray]:
        """Float32 audio pieces while the text is being spoken, sentence by sentence. The first piece of a sentence is ready after
        its first frame; later ones hold about `chunk_frames` frames of 80 ms. Leaving the loop early stops the synthesis."""
        pauses = check_pauses(pauses)
        latents, chunks = load_voice(voice), _chunks(text, max_chars)
        seed = random.getrandbits(32) if seed is None else seed
        return self._stream(
            chunks, latents, seed, (temperature, eos_threshold, max_seconds, chunk_frames), pause_ms, pauses
        )

    def _stream(self, chunks, voice, seed, options, pause_ms, pauses):
        for i, (phonemes, boundary) in enumerate(chunks):
            pieces = self._engine.stream((phonemes, voice, seed + i), *options)
            try:
                yield from pieces
            finally:
                pieces.close()
            if i + 1 < len(chunks):
                silence = _silence(boundary, pause_ms, pauses)
                if len(silence):
                    yield silence


def _silence(boundary: str, pause_ms: float | None, pauses: dict[str, float] | None) -> np.ndarray:
    return np.zeros(int(pause_after(boundary, pause_ms, pauses) * SAMPLE_RATE / 1000), np.float32)
