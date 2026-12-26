"""DongLao-TTS on the CPU with the Rust runtime (GGUF weights), without PyTorch or ONNX Runtime.

    from donglaotts_rs import RustTTS
    tts = RustTTS.from_pretrained()                       # downloads the f16 model once (77 MiB)
    tts.synthesize("Xin chào các bạn.", "bich-tinh").save("hello.wav")
    for piece in tts.stream("Xin chào các bạn."): ...     # float32 pieces, 24 kHz, while the text is being spoken
    me = tts.clone_voice("me.wav")                        # a voice from 3-5 s of clean speech
    tts.synthesize("Đây là giọng của tôi.", me).save("me_too.wav")

Text, voices and the pronunciation dictionary work as in `donglaotts`. A DongLao-TTS v2 GGUF file is recognised by itself:
its voices are `[4 + frames, 64]` (speaker embedding, then latents), and `clone_voice` computes both.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from donglaotts.hub import repo_id, snapshot_download
from donglaotts.prompt import trim_prompt
from donglaotts.resample import resample
from donglaotts.text import Phonemes, check_pauses, pause_after, phonemize, split_chunks
from donglaotts.voices import DEFAULT_VOICE, builtin_id, load_builtin

from ._core import Encoder, Engine
from ._encoder import encoder_file, local_encoder_file, speaker_encoder_dir

__all__ = ["SAMPLE_RATE", "Phonemes", "RustTTS", "Synthesis", "VoiceEncoder", "load_voice", "save_voice"]

SAMPLE_RATE = 24_000
REPO = "DongLao/DongLao-TTS-v1"
REPO_V2 = "DongLao/DongLao-TTS-v2"
FRAME = 1920  # samples per frame of a voice
MAX_VOICE_SECONDS = 5.0  # the model was trained with voice prompts of at most this length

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


def load_voice(voice: Voice, speaker: bool = False) -> np.ndarray:
    """[frames, 64] float32 voice of a built-in voice id, a `.npy` file (`DongLaoTTS.save_voice`) or an array. `speaker=True`:
    a built-in id gives its v2 voice (speaker embedding in front); files and arrays are returned as they are."""
    if isinstance(voice, (str, Path)):
        builtin = builtin_id(voice)
        if builtin is None and not Path(voice).exists():
            builtin = str(voice)  # raises KeyError with the list of voices
        if builtin is not None:
            voice = load_builtin(builtin, speaker=True) if speaker else load_builtin(builtin)
        else:
            voice = np.load(voice)
    voice = np.asarray(voice, np.float32)
    if voice.ndim == 3 and voice.shape[0] == 1:
        voice = voice[0]
    if voice.ndim != 2 or voice.shape[1] != 64:
        raise ValueError(f"a voice has the shape [frames, 64], got {voice.shape}")
    return voice


def save_voice(path: str | Path, voice: np.ndarray) -> None:
    """Writes a voice as `.npy`, the format of `load_voice` and of every other DongLao-TTS runtime."""
    with open(path, "wb") as f:  # np.save would add ".npy" to a name without it
        np.save(f, np.ascontiguousarray(load_voice(voice)))


def _threads(threads: int | None) -> int:
    return max(1, threads if threads is not None else min(4, os.cpu_count() or 1))


class VoiceEncoder:
    """Makes voices from recordings. `RustTTS.clone_voice` is enough for one voice; this class stays loaded (about 200 MB) for many.
    Clone only voices whose owner has agreed to it."""

    def __init__(self, model: str | Path, threads: int | None = None, speaker_encoder: str | Path | None = None):
        """`speaker_encoder`: the `speaker_encoder` folder of a v2 release; voices then start with the speaker embedding."""
        if not Path(model).is_file():
            raise FileNotFoundError(f"no GGUF file at {model}")
        self._encoder = Encoder(model, _threads(threads))
        self._speaker = None
        if speaker_encoder is not None:
            from donglaottsv2.speaker_numpy import SpeakerEncoder

            self._speaker = SpeakerEncoder(speaker_encoder)

    @classmethod
    def from_pretrained(cls, repo: str = REPO, threads: int | None = None) -> VoiceEncoder:
        """The first call downloads the codec of the release (374 MB) and keeps 164 MB of it. A v2 repository also brings
        its speaker encoder (100 MB)."""
        speaker = speaker_encoder_dir(repo) if "-v2" in repo else None
        return cls(encoder_file(repo), threads, speaker)

    def encode(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """[frames, 64] float32 voice of a recording: a file (wav, flac, ogg, mp3), or an array with its `sample_rate`, `[samples]` or
        `[samples, channels]`. 3-5 s of clean speech work best; noise is cloned too. A longer recording is cut at a pause within
        its first 5 s."""
        if isinstance(audio, (str, Path)):
            import soundfile as sf

            wav, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
        else:
            if sample_rate is None:
                raise ValueError("an array needs its sample_rate")
            wav = np.asarray(audio, np.float32)
        if wav.ndim == 2:
            wav = wav.mean(1)
        if wav.ndim != 1:
            raise ValueError(f"audio has the shape [samples] or [samples, channels], got {wav.shape}")
        embedding = None if self._speaker is None else self._speaker.embed(wav, sample_rate)  # the whole clip
        wav = resample(wav, sample_rate, SAMPLE_RATE)
        if len(wav) < 4 * FRAME:
            raise ValueError("the recording is too short: at least 0.3 s of speech are needed, 3-5 s are best")
        wav = trim_prompt(wav, SAMPLE_RATE, MAX_VOICE_SECONDS, FRAME)
        if len(wav) < 4 * FRAME:
            raise ValueError("the recording is too short without the silence at its start")
        latents = self._encoder.encode(wav)
        if embedding is None:
            return latents
        from donglaottsv2.voice import pack_voice

        return pack_voice(embedding, latents)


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
        self._model, self._threads = Path(model), _threads(threads)
        self._engine = Engine(model, self._threads)
        self.speaker_voice = self._engine.speaker_dim > 0  # v2
        self._repo = REPO_V2 if self.speaker_voice else REPO

    @classmethod
    def from_pretrained(cls, repo: str = REPO, precision: str = "f16", threads: int | None = None) -> RustTTS:
        """Download (once) and load a released model. precision: "f16" (recommended), "q8_0" (smallest) or "f32"."""
        folder = snapshot_download(repo_id(repo, f"{precision}-gguf"), allow_patterns=["*.gguf"])
        tts = cls(next(Path(folder).glob("*.gguf")), threads)
        tts._repo = repo
        return tts

    def clone_voice(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """A voice from a recording, for `synthesize` and `stream`; see `VoiceEncoder.encode`. The encoder is loaded for this call only:
        keep the result, or store it with `save_voice`."""
        local = self._model.resolve().parent.parent.parent / "pytorch"  # <release>/gguf/student/<model>.gguf
        codec, speaker = local / "codec" / "model.safetensors", local / "speaker_encoder"
        if self.speaker_voice and codec.is_file() and (speaker / "model.safetensors").is_file():
            encoder = VoiceEncoder(local_encoder_file(codec), self._threads, speaker)
        else:
            encoder = VoiceEncoder.from_pretrained(self._repo, self._threads)
        return encoder.encode(audio, sample_rate)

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
        voices = [self._voice(v) for v in voice] if many else [self._voice(voice)] * len(texts)
        if len(voices) != len(texts):
            raise ValueError(f"{len(texts)} texts but {len(voices)} voices")
        seed = self._seed(seed)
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
        latents, chunks = self._voice(voice), _chunks(text, max_chars)
        seed = self._seed(seed)
        return self._stream(
            chunks, latents, seed, (temperature, eos_threshold, max_seconds, chunk_frames), pause_ms, pauses
        )

    def _voice(self, voice: Voice) -> np.ndarray:
        return load_voice(voice, speaker=self.speaker_voice)

    def _seed(self, seed: int | None) -> int:
        """v1: a different take on every call; v2: seed 42, as the other v2 runtimes."""
        if seed is not None:
            return seed
        return 42 if self.speaker_voice else random.getrandbits(32)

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
