"""High-level inference API: `DongLaoTTS.from_pretrained(...)`, `encode_voice`, `synthesize`.

from donglaotts import DongLaoTTS
tts = DongLaoTTS.from_pretrained("weights/v1", variant="student")   # or a Hugging Face repo id
voice = tts.encode_voice("reference.wav")                            # up to 5 s of a clip (ended at a pause) define the voice
out = tts.synthesize("Xin chào các bạn, hôm nay trời đẹp quá.", voice)
tts.save_wav("out.wav", out)
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from donglaotts.audio import fade_in, fade_out
from donglaotts.codec import DongLaoCodec
from donglaotts.lexicon import get_lexicon
from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.models.sampling import generate, generate_iter
from donglaotts.phoneme import phonemize_text
from donglaotts.prompt import trim_prompt
from donglaotts.resample import resample
from donglaotts.text import Phonemes, check_pauses, pause_after, split_chunks
from donglaotts.utils.config import Config, load_config

logger = logging.getLogger(__name__)

# Frames kept after the EOS logit passes the threshold. The model's own default (4) keeps 160 ms that only hold decoder noise
# (measured: the last 3 frames sit 25-60 dB under the speech and sometimes burst after a silent frame: an audible "hiss").
DEFAULT_EOS_COUNTDOWN = 2

VARIANTS = ("student", "teacher")
MAX_VOICE_PROMPT_SEC = 5.0  # the model was trained with prompts of at most 5 s


@dataclass
class Synthesis:
    audio: np.ndarray  # float32 mono in [-1, 1]
    sample_rate: int
    seconds: float
    eos_fired: bool  # False: the utterance hit max_seconds without the model ending it (often a sign of bad text)
    chunks: int = 1

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sample_rate

    def save(self, path: str | Path) -> None:
        """Write a 16-bit PCM wav."""
        sf.write(str(path), self.audio, self.sample_rate, subtype="PCM_16")


def pytorch_dir(release: str | Path) -> Path:
    """The PyTorch part of a local release: `<release>/pytorch` (student/, teacher/, codec/, phonemes.json).
    A directory that already is that part (e.g. a snapshot of the `DongLao-TTS-v1` repo) is returned as is."""
    p = Path(release)
    return p / "pytorch" if (p / "pytorch").is_dir() else p


def resolve_assets(source: str | Path, variant: str, revision: str | None = None) -> Path:
    """The PyTorch directory of a local release folder, or of the PyTorch repo `OWNER/DongLao-TTS-v1` (downloaded to the HF cache)."""
    path = Path(source)
    if path.is_dir():
        return pytorch_dir(path)
    from donglaotts._hf import snapshot_download

    patterns = [f"{variant}/*", "codec/*", "speaker_encoder/*", "phonemes.json"]  # speaker_encoder: v2 only
    return Path(snapshot_download(repo_id=str(source), revision=revision, allow_patterns=patterns))


class DongLaoTTS:
    speaker_voice = False  # True: voices carry a speaker embedding (DongLao-TTS v2, see donglaottsv2.voice)
    default_seed: int | None = None  # None: a different take on every call

    def __init__(self, flow_lm: FlowLMModel, codec: DongLaoCodec, config: Config, device: str | torch.device):
        self.config = config
        self.device = torch.device(device)
        self.flow_lm = flow_lm.to(self.device).eval()
        self.codec = codec.to(self.device).eval()
        self.sample_rate = config.codec.sample_rate
        self.frame_rate = config.codec.frame_rate
        self.tokenizer = flow_lm.conditioner.tokenizer
        self._lock = threading.Lock()  # one generation at a time per model

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(
        cls,
        source: str | Path = "weights/v1",
        variant: str = "student",
        device: str | None = None,
        revision: str | None = None,
        checkpoint: str | Path | None = None,
    ) -> "DongLaoTTS":
        """Load a released model.

        source: release directory (`weights/v1`, uses its `pytorch/` folder) or Hugging Face repo id; variant: "student" (6 layers, fast, no CFG) or
        "teacher" (24 layers, CFG 2.0, slower). checkpoint: instead of the release weights, a training checkpoint
        (`checkpoint_*.pt`, EMA weights) or a `model.safetensors`; the config still comes from `source/variant`."""
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        root = resolve_assets(source, variant, revision)
        if not (root / variant / "config.yaml").exists():
            raise FileNotFoundError(
                f"the {variant} model is not in {root}. Download it with: "
                f"donglaotts download <repo> --formats pytorch --variants student,teacher"
            )
        config = load_config(root / variant / "config.yaml", assets_dir=root)
        if config.flow_lm.flow.speaker_dim and cls is DongLaoTTS:  # a v2 release: the class with a speaker encoder
            from donglaottsv2.inference import DongLaoTTSv2 as cls
        from donglaotts.training.modules.builders import build_codec, build_flow_lm, load_flow_lm_state

        flow_lm = build_flow_lm(config)
        weights = Path(checkpoint) if checkpoint else root / variant / "model.safetensors"
        state = load_flow_lm_state(weights, use_ema=True)
        flow_lm.load_state_dict(state, strict=True)
        codec = build_codec(config)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("loaded %s from %s on %s", variant, weights, device)
        return cls(flow_lm, codec, config, device, **cls._load_extras(root))

    @classmethod
    def _load_extras(cls, root: Path) -> dict:
        """Extra constructor arguments read from the release directory (v2: the speaker encoder)."""
        return {}

    # ------------------------------------------------------------------ voices
    @torch.no_grad()
    def encode_voice(
        self, audio: str | Path | np.ndarray | torch.Tensor, sample_rate: int | None = None
    ) -> torch.Tensor:
        """Voice prompt latents [frames, 64] of a reference clip (mono-mixed, resampled to 24 kHz, at most 5 s, ended at a pause).
        Clean speech of 3-5 s works best; background noise and level changes carry into the clone."""
        wav, sr = self._read_audio(audio, sample_rate)
        wav = wav.to(self.device)
        if sr != self.sample_rate:
            wav = torch.from_numpy(resample(wav.cpu().numpy(), sr, self.sample_rate)).to(self.device)
        # end a long clip at a pause (not in the middle of a word) on the codec frame grid, with a short fade-out
        wav = torch.from_numpy(
            trim_prompt(wav.cpu().numpy(), self.sample_rate, MAX_VOICE_PROMPT_SEC, self.codec.frame_size)
        ).to(self.device)
        if len(wav) < self.codec.frame_size * 4:
            raise ValueError("reference audio is too short (need at least ~0.3 s of speech)")
        return self.codec.encode_to_latent(wav[None, None])[0].float().cpu()

    @staticmethod
    def _read_audio(audio, sample_rate: int | None) -> tuple[torch.Tensor, int]:
        """A file, array or tensor -> (mono float32 tensor, sample rate)."""
        if isinstance(audio, (str, Path)):
            wav, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            return torch.from_numpy(wav.mean(1)), sr
        wav = torch.as_tensor(audio, dtype=torch.float32)
        if wav.ndim == 2:
            wav = wav.mean(0 if wav.shape[0] < wav.shape[1] else 1)
        if sample_rate is None:
            raise ValueError("sample_rate is required for arrays/tensors")
        return wav, sample_rate

    @staticmethod
    def save_voice(path: str | Path, voice: torch.Tensor) -> None:
        np.save(str(path), np.ascontiguousarray(voice.cpu().numpy(), dtype=np.float32))

    @staticmethod
    def load_voice(path: str | Path) -> torch.Tensor:
        """A built-in voice by its id, `load_voice("thach-hung")` (list: `donglaotts.voices.voices()`), or a saved voice file (.npy)."""
        from donglaotts.voices import builtin_id, load_builtin

        voice_id = builtin_id(path)
        if voice_id is not None:
            return torch.from_numpy(load_builtin(voice_id))
        if not Path(path).exists():
            load_builtin(str(path))  # raises KeyError that explains what can be given
        return torch.from_numpy(np.load(str(path))).float()

    # ------------------------------------------------------------------ synthesis
    def _synthesize_one(
        self,
        text: str,
        voice: torch.Tensor,
        temperature: float,
        cfg: float,
        eos_threshold: float,
        eos_countdown: int,
        max_seconds: float,
    ) -> tuple[torch.Tensor, bool]:
        tokens = self._encode_text(text)  # adds the final "." and applies the pronunciation dictionary
        trace: list[torch.Tensor] = []
        dev = self.device
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            latents = generate(
                self.flow_lm,
                [tokens],
                [voice.to(dev)],
                max_frames=int(max_seconds * self.frame_rate),
                temp=temperature,
                cfg_coef=cfg,
                eos_threshold=eos_threshold,
                eos_countdown=eos_countdown,
                eos_trace=trace,
            )[0]
        fired = bool(trace) and bool((torch.stack(trace, dim=1)[0] > eos_threshold).any())
        return latents, fired

    @torch.no_grad()
    def synthesize(
        self,
        text: str,
        voice: torch.Tensor,
        temperature: float | None = None,
        cfg: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
        max_seconds: float = 20.0,
        seed: int | None = None,
        fade_out_ms: float = 40.0,
        pause_ms: float | None = None,
        pauses: dict[str, float] | None = None,
        max_chars: int = 180,
    ) -> Synthesis:
        """Text -> speech in the voice of `voice` (from `encode_voice`). Long text is split into sentences
        (<= max_chars) that are synthesised one by one with the same voice and joined with silence: by punctuation (default 0.7 s after a
        line break, 0.4 s after a sentence, 0.22 s after a comma where a long sentence is cut, 0.08 s at a cut on a space;
        `donglaotts.text.PAUSE_MS`). Change some of them with `pauses={"sentence": 500, "paragraph": 900}` (ms), or give `pause_ms`
        for the same silence after every chunk (0 = none).

        temperature: sampling noise (defaults: student 0.5, teacher 0.7; lower = steadier, higher = more varied, ~1 = risky);
        cfg: classifier-free guidance (student 1.0 = off, it is baked in; teacher 2.0, >= 3 drops words);
        eos_threshold: stop when the EOS logit exceeds it (default -4); eos_countdown: frames kept after EOS (80 ms each, default 2: the frames after that are only decoder noise)."""
        c = self.config
        temperature = c.default_temperature if temperature is None else temperature
        cfg = c.default_cfg_coef if cfg is None else cfg
        eos_threshold = c.default_eos_threshold if eos_threshold is None else eos_threshold
        pauses = check_pauses(pauses)
        chunks = (
            [(text, "paragraph")]
            if isinstance(text, Phonemes)
            else (split_chunks(text, max_chars) or [(text, "paragraph")])
        )
        pieces: list[torch.Tensor] = []
        all_fired = True
        seed = self.default_seed if seed is None else seed
        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
            for i, (chunk, boundary) in enumerate(chunks):
                latents, fired = self._synthesize_one(
                    chunk, voice, temperature, cfg, eos_threshold, eos_countdown, max_seconds
                )
                all_fired &= fired
                if latents.shape[0] < 2:
                    continue
                wav = self.codec.decode_from_latent(latents[None].to(self.device))[0, 0].float()
                wav = fade_out(fade_in(wav, self.sample_rate, 20.0), self.sample_rate, fade_out_ms)
                pieces.append(wav.cpu())
                if i < len(chunks) - 1:
                    pieces.append(torch.zeros(int(pause_after(boundary, pause_ms, pauses) * self.sample_rate / 1000)))
        if not pieces:
            raise RuntimeError("the model generated no audio (empty text, or EOS fired immediately)")
        audio = torch.cat(pieces).numpy()
        return Synthesis(audio, self.sample_rate, len(audio) / self.sample_rate, all_fired, len(chunks))

    @torch.no_grad()
    def synthesize_batch(
        self,
        texts: list[str],
        voices: torch.Tensor | list[torch.Tensor],
        temperature: float | None = None,
        cfg: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
        max_seconds: float = 20.0,
        seed: int | None = None,
        fade_out_ms: float = 40.0,
    ) -> list[Synthesis]:
        """Several utterances in ONE backbone pass per frame (throughput mode for servers and dataset generation).

        `voices`: one voice per text, or a single voice used for all. Each text is one utterance (no sentence splitting: keep each
        under ~20 s of speech). Rows may differ in length; a finished row stops independently. Same sampling as `synthesize`."""
        if not texts:
            return []
        voices = [voices] * len(texts) if isinstance(voices, torch.Tensor) else list(voices)
        if len(voices) != len(texts):
            raise ValueError("need one voice per text (or a single voice)")
        c = self.config
        temperature = c.default_temperature if temperature is None else temperature
        cfg = c.default_cfg_coef if cfg is None else cfg
        eos_threshold = c.default_eos_threshold if eos_threshold is None else eos_threshold
        rows = [self._encode_text(t) for t in texts]  # final ".", pronunciation dictionary
        dev = self.device
        trace: list[torch.Tensor] = []
        seed = self.default_seed if seed is None else seed
        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                latents = generate(
                    self.flow_lm,
                    rows,
                    [v.to(dev) for v in voices],
                    max_frames=int(max_seconds * self.frame_rate),
                    temp=temperature,
                    cfg_coef=cfg,
                    eos_threshold=eos_threshold,
                    eos_countdown=eos_countdown,
                    eos_trace=trace,
                )
            fired = (torch.stack(trace, dim=1) > eos_threshold).any(dim=1).tolist() if trace else [False] * len(rows)
            out = []
            for lat, f in zip(latents, fired, strict=True):
                if lat.shape[0] < 2:
                    out.append(Synthesis(np.zeros(0, np.float32), self.sample_rate, 0.0, bool(f)))
                    continue
                wav = self.codec.decode_from_latent(lat[None].to(dev))[0, 0].float()
                wav = fade_out(fade_in(wav, self.sample_rate, 20.0), self.sample_rate, fade_out_ms).cpu().numpy()
                out.append(Synthesis(wav, self.sample_rate, len(wav) / self.sample_rate, bool(f)))
        return out

    # ------------------------------------------------------------------ streaming
    def _encode_text(self, text: str) -> torch.Tensor:
        if not isinstance(text, Phonemes):
            text = text.strip()
            if text and text[-1] not in ".!?…\"'":
                text += "."
        lex = get_lexicon()
        if lex and not isinstance(text, Phonemes):  # pronunciation dictionary (donglaotts.lexicon)
            text = Phonemes(lex.phonemize(text, phonemize_text))
        ids = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        if getattr(self.tokenizer, "dropped", 0):
            logger.warning("%d symbols outside the phoneme vocabulary were dropped", self.tokenizer.dropped)
            self.tokenizer.dropped = 0
        if len(ids) == 0:
            raise ValueError(f"nothing to say in {text!r}")
        return ids

    def _stream_decoder(self):
        if getattr(self, "_sdec", None) is None:
            from donglaotts.codec.streaming import StreamingDecoder

            fl = self.flow_lm
            self._sdec = StreamingDecoder(self.codec, fl.emb_mean, fl.emb_std).to(self.device).eval()
        return self._sdec

    def stream_batch(
        self,
        texts: list[str],
        voices: torch.Tensor | list[torch.Tensor],
        temperature: float | None = None,
        cfg: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
        max_seconds: float = 20.0,
        seed: int | None = None,
        fade_out_ms: float = 40.0,
        chunk_frames: int = 8,
        first_frames: int = 1,
    ):
        """`synthesize_batch` with streaming: a generator of `(i, piece, last)`; `piece` is float32 audio (numpy, 24 kHz) of text i and `last`
        is True on the final piece of that text (which may be empty). The first piece of every text holds `first_frames` frames (80 ms
        each, default 1: lowest latency), the following ones `chunk_frames` (default 8: measured within about 5% of `synthesize_batch` throughput).

        Rows of different length are handled without waiting for the longest: the codec decoder is stateful and runs ONE batched call per
        window on the rows still speaking, a row that ends inside a window is decoded on its own and its last piece is sent at once, and
        finished rows cost no more decoding (the backbone keeps them in the batch, which is nearly free on a GPU). The pieces of one text
        joined equal `synthesize_batch(...)[i].audio` up to float rounding of the chunked decoder (about 1e-6; about 1e-3 on a GPU with TF32 convolutions). Stop iterating to cancel the rest."""
        if not texts:
            return
        voices = [voices] * len(texts) if isinstance(voices, torch.Tensor) else list(voices)
        if len(voices) != len(texts):
            raise ValueError("need one voice per text (or a single voice)")
        c = self.config
        temperature = c.default_temperature if temperature is None else temperature
        cfg = c.default_cfg_coef if cfg is None else cfg
        eos_threshold = c.default_eos_threshold if eos_threshold is None else eos_threshold
        rows = [self._encode_text(t) for t in texts]
        seed = self.default_seed if seed is None else seed
        yield from self._stream_rows(
            rows,
            voices,
            temperature,
            cfg,
            eos_threshold,
            eos_countdown,
            max_seconds,
            seed,
            fade_out_ms,
            chunk_frames,
            first_frames,
        )

    @torch.no_grad()
    def _stream_rows(
        self,
        rows,
        voices,
        temperature,
        cfg,
        eos_threshold,
        eos_countdown,
        max_seconds,
        seed,
        fade_out_ms,
        chunk_frames,
        first_frames,
    ):
        B, dev, sr = len(rows), self.device, self.sample_rate
        sdec = self._stream_decoder()
        wdtype = self.codec.decoder.model[1].weight.dtype
        hold = int(sr * fade_out_ms / 1000)
        state = [torch.zeros(B, ch, n, device=dev, dtype=wdtype) for ch, n in sdec.state_shapes]
        tail = [
            np.zeros(0, np.float32) for _ in range(B)
        ]  # the last `hold` samples of a row wait until its end is known
        n_frames = [0] * B
        started = [False] * B
        finished = [False] * B
        win: list[torch.Tensor] = []  # latents of the current window: [B, C] per step
        valid = [0] * B  # frames of every row inside the window

        def decode(idx: list[int], lat: torch.Tensor):
            """lat [len(idx), T, C] -> wav [len(idx), T * frame] (numpy); updates the decoder state of those rows."""
            sel = torch.tensor(idx, device=dev)
            st = [s[sel] for s in state]
            with torch.autocast(device_type=dev.type, enabled=False):
                out = sdec(lat.to(wdtype), *st)
            for s, ns in zip(state, out[1:], strict=True):
                s[sel] = ns
            return out[0][:, 0].float().cpu().numpy()

        def push(r: int, wav: np.ndarray, last: bool):
            """Hold back the fade-out tail and fade in the start; returns (i, piece, last) items."""
            res = []
            if len(wav):
                if not started[r]:
                    wav = fade_in(torch.from_numpy(wav), sr, 20.0).numpy()
                    started[r] = True
                buf = np.concatenate([tail[r], wav])
                if len(buf) > hold:
                    res.append((r, buf[:-hold] if hold else buf, False))
                    buf = buf[-hold:] if hold else buf[:0]
                tail[r] = buf
            if last:
                t = tail[r]
                if n_frames[r] >= 2 and len(t):
                    t = fade_out(torch.from_numpy(t), sr, fade_out_ms).numpy()
                    res.append((r, t, True))
                else:
                    res.append((r, np.zeros(0, np.float32), True))
                tail[r] = np.zeros(0, np.float32)
            return res

        def flush(ending: bool):
            """Decode the current window. A row is 'full' if it spoke in every step of it; any other row with frames has ended inside it."""
            nonlocal win, valid
            if not win and not ending:
                return []
            T = len(win)
            stack = torch.stack(win, dim=1) if win else None  # [B, T, C]
            out = []
            full = [r for r in range(B) if T and valid[r] == T and not finished[r]]
            part = [r for r in range(B) if 0 < valid[r] < T and not finished[r]]
            if full:
                wav = decode(full, stack[torch.tensor(full, device=dev)])
                for k, r in enumerate(full):
                    n_frames[r] += T
                    out += push(r, wav[k], ending)
                    if ending:
                        finished[r] = True
            by_len: dict[int, list[int]] = {}
            for r in part:  # ended inside the window: rows with the same number of frames share one decoder call
                by_len.setdefault(valid[r], []).append(r)
            for v, grp in by_len.items():
                wav = decode(grp, stack[torch.tensor(grp, device=dev), :v])
                for k, r in enumerate(grp):
                    n_frames[r] += v
                    out += push(r, wav[k], True)
                    finished[r] = True
            for r in range(
                B
            ):  # rows that produced nothing in this window and were still open have ended earlier or never spoke
                if valid[r] == 0 and not finished[r] and (ending or ended_rows[r]):
                    out += push(r, np.zeros(0, np.float32), True)
                    finished[r] = True
            win, valid = [], [0] * B
            return out

        ended_rows = [False] * B
        sent_first = False
        with self._lock:
            if seed is not None:
                torch.manual_seed(seed)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                gen = generate_iter(
                    self.flow_lm,
                    rows,
                    [v.to(dev) for v in voices],
                    max_frames=int(max_seconds * self.frame_rate),
                    temp=temperature,
                    cfg_coef=cfg,
                    eos_threshold=eos_threshold,
                    eos_countdown=eos_countdown,
                )
                for latent, emit, _t in gen:
                    for r, e in enumerate(emit):
                        if e:
                            valid[r] += 1
                        else:
                            ended_rows[r] = True
                    win.append(latent.float())
                    target = first_frames if not sent_first else chunk_frames
                    if len(win) >= target:  # rows that end inside a window are decoded and closed when it closes
                        sent_first = True
                        yield from flush(False)
            yield from flush(True)

    def stream(
        self,
        text: str,
        voice: torch.Tensor,
        temperature: float | None = None,
        cfg: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int = DEFAULT_EOS_COUNTDOWN,
        max_seconds: float = 20.0,
        seed: int | None = None,
        fade_out_ms: float = 40.0,
        pause_ms: float | None = None,
        pauses: dict[str, float] | None = None,
        max_chars: int = 180,
        chunk_frames: int = 4,
        first_frames: int = 1,
    ):
        """`synthesize` with streaming: a generator of float32 audio pieces (numpy, 24 kHz). The first piece comes after `first_frames` frames
        (80 ms of audio each); the next ones hold `chunk_frames`. Long text is split into sentences like `synthesize` (silence between them: `pauses` / `pause_ms`, as in `synthesize`); a `Phonemes` value is one utterance. The pieces joined equal `synthesize(...).audio` up to float rounding."""
        c = self.config
        temperature = c.default_temperature if temperature is None else temperature
        cfg = c.default_cfg_coef if cfg is None else cfg
        eos_threshold = c.default_eos_threshold if eos_threshold is None else eos_threshold
        pauses = check_pauses(pauses)
        chunks = (
            [(text, "paragraph")]
            if isinstance(text, Phonemes)
            else (split_chunks(text, max_chars) or [(text, "paragraph")])
        )
        seed = self.default_seed if seed is None else seed  # set once, before the first chunk (as synthesize does)
        for i, (chunk, _boundary) in enumerate(chunks):
            if i and pause_after(chunks[i - 1][1], pause_ms, pauses) > 0:
                yield np.zeros(
                    int(pause_after(chunks[i - 1][1], pause_ms, pauses) * self.sample_rate / 1000), np.float32
                )
            ids = self._encode_text(chunk)
            for _i, piece, _last in self._stream_rows(
                [ids],
                [voice],
                temperature,
                cfg,
                eos_threshold,
                eos_countdown,
                max_seconds,
                seed if i == 0 else None,
                fade_out_ms,
                chunk_frames,
                first_frames,
            ):
                if len(piece):
                    yield piece

    @staticmethod
    def save_wav(path: str | Path, result: Synthesis) -> None:
        result.save(path)
