"""CPU runtime for the exported DongLao-TTS student: onnxruntime + numpy only (sea-g2p for text, soundfile for wav io).

    from donglaotts.onnx import OnnxTTS
    tts = OnnxTTS("weights/v1/onnx/student")
    voice = tts.encode_voice("ref.wav")              # 64-d prompt latents; cache them with save_voice / load_voice
    wav, info = tts.synthesize("xin chào, đây là giọng nói tổng hợp.", voice)     # float32 [-1, 1] mono at tts.sample_rate
    for piece in tts.stream("câu dài ...", voice): ...                           # audio while it is generated (80 ms frames)
    for piece in tts.stream_long(long_text, voice): ...                          # sentence by sentence, any length

Generation matches donglaotts.models.sampling.generate (cfg 1.0): prefill [bos | voice | phonemes | bos latent], then one latent per 80 ms frame with the KV
cache, a 1-step LSD flow head and an EOS head with a countdown. The waveform is decoded by a STATEFUL streaming decoder in a second thread
(exact: equal to decoding the whole utterance at once) while the next frames are generated.

Memory: the weights are memory-mapped (see export.py), the two backbone graphs share one weights file, the 300 MB reference encoder is loaded
only when a reference is encoded (and released after it unless keep_encoder=True), and the decoder keeps O(chunk) activations whatever the length.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

from donglaotts.text import Phonemes, check_pauses, pause_after, split_chunks, split_text

from .encoder import prepare_reference
from .frontend import PhonemeFrontend

# frames kept after EOS; released configs say 4, but the last 3 frames only hold decoder noise (see donglaotts.inference)
DEFAULT_EOS_COUNTDOWN = 2


class OnnxTTS:
    speaker_voice = False  # True: a v2 export (donglaottsv2.onnx_runtime), voices carry a speaker embedding
    default_seed = 0

    def __new__(cls, model_dir: str | Path = "models", *args, **kwargs):
        if cls is OnnxTTS:
            config = Path(model_dir) / "config.json"
            if config.is_file() and json.loads(config.read_text()).get("speaker_dim"):
                from donglaottsv2.onnx_runtime import OnnxTTSv2

                cls = OnnxTTSv2
        return super().__new__(cls)

    def _head_feeds(self, voices: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Inputs the LM graphs take besides latent and noise, one row per voice (v2: the speaker embedding)."""
        return {}

    @classmethod
    def from_pretrained(
        cls, source: str | Path = "weights/v1/onnx/student", revision: str | None = None, **kwargs
    ) -> OnnxTTS:
        """A local export directory, or the Hugging Face repo `OWNER/DongLao-TTS-v1-onnx` (downloaded to the HF cache)."""
        path = Path(source)
        if not path.is_dir():
            from donglaotts._hf import snapshot_download

            path = Path(snapshot_download(repo_id=str(source), revision=revision))
        return cls(path, **kwargs)

    def __init__(
        self,
        model_dir: str | Path = "models",
        threads: int = 4,
        lm_threads: int = 4,
        keep_encoder: bool = False,
        chunk_frames: int = 4,
        arena: bool = True,
        first_chunk: int = 1,
    ):
        """threads: intra-op threads of the decoder / encoder; lm_threads: of the per-frame step (memory-bandwidth bound: more does not help);
        first_chunk: frames in the FIRST decoder call (1 = lowest time to first audio, ~25 ms vs ~49 ms with 4); the next call takes 2 frames,
        then chunk_frames.
        chunk_frames: latent frames per decoder call while streaming (smaller = lower latency, a little more overhead);
        keep_encoder: keep the reference encoder loaded after encode_voice (+300 MB, saves ~0.3 s per call);
        arena: onnxruntime's CPU memory arena (default on: measured 434 MiB steady RSS vs 619 with it off, because the arena hands the encoder's
        scratch memory back cleanly; speed equal or slightly better)."""
        self.dir = Path(model_dir)
        self.cfg = json.loads((self.dir / "config.json").read_text())
        c = self.cfg
        self.sample_rate, self.frame_size, self.ldim = c["sample_rate"], c["frame_size"], c["latent_dim"]
        self.n_layers, self.heads, self.head_dim, self.d_model = (
            c["n_layers"],
            c["n_heads"],
            c["head_dim"],
            c["d_model"],
        )
        self.defaults = c["defaults"]
        self.threads, self.lm_threads = threads, lm_threads
        self.keep_encoder, self.chunk_frames, self._arena = keep_encoder, chunk_frames, arena
        self.first_chunk = max(1, min(first_chunk, chunk_frames))
        consts = np.load(self.dir / "constants.npz")
        self.bos = consts["bos_emb"].astype(np.float32).reshape(1, -1)
        self._cos = consts["rope_cos"].astype(np.float32).reshape(-1, 1, 1, self.head_dim)
        self._sin = consts["rope_sin"].astype(np.float32).reshape(-1, 1, 1, self.head_dim)
        self.frontend = PhonemeFrontend(self.dir / "vocab.json")
        self.prefix = self._session("prefix.onnx", 1)
        self.lm = self._session("lm_step.onnx", lm_threads)  # prefill: the whole condition at once
        self.lm_fast = self._session("lm_step_fast.onnx", lm_threads)  # one new frame
        self.decoder, self.decoder_kind = self._load_decoder(threads)
        self._encoder: ort.InferenceSession | None = None
        self._lock = threading.Lock()
        self._past_names = [f"past_{kv}_{i}" for i in range(self.n_layers) for kv in "kv"]
        self._empty_past = {n: np.zeros((1, self.heads, 0, self.head_dim), np.float32) for n in self._past_names}
        self._no_prefix = np.zeros((1, 0, self.d_model), np.float32)
        self._state_names = [f"state_{i}" for i in range(len(c["decoder_states"]))]
        self._state_shapes = [tuple(s) for s in c["decoder_states"]]

    def _load_decoder(self, threads: int):
        g = self.cfg.get("decoder_graphs", {})
        return self._session(g.get("standard", "decoder_stream.onnx"), threads), "standard"

    def _session(self, name: str, threads: int) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        so.enable_cpu_mem_arena = self._arena
        so.enable_mem_pattern = self._arena
        return ort.InferenceSession(str(self.dir / name), so, providers=["CPUExecutionProvider"])

    # ------------------------------------------------------------------ voice prompt
    def release_encoder(self) -> None:
        with self._lock:
            self._encoder = None

    def encode_voice(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """Voice prompt latents [1, F, 64] from a reference clip: at most `max_voice_prompt_sec` (ended at a pause), mono, 24 kHz, whole frames.
        Loads the encoder when needed and releases it afterwards unless keep_encoder=True."""
        w = prepare_reference(
            audio, sample_rate, self.sample_rate, float(self.cfg["max_voice_prompt_sec"]), self.frame_size
        )
        with self._lock:
            if self._encoder is None:
                self._encoder = self._session("encoder.onnx", self.threads)
            enc = self._encoder
        voice = enc.run(None, {"wave": w[None, None]})[0].astype(np.float32)
        if not self.keep_encoder:
            self.release_encoder()
        return voice

    @staticmethod
    def save_voice(path: str | Path, voice: np.ndarray) -> None:
        """[frames, 64] float32, C order: the same file format as `donglaotts.DongLaoTTS.save_voice` and the C++ runtime."""
        np.save(str(path), np.ascontiguousarray(np.asarray(voice, np.float32).reshape(-1, voice.shape[-1])))

    @staticmethod
    def load_voice(path: str | Path) -> np.ndarray:
        """A built-in voice by its id, `load_voice("thach-hung")`, or a saved voice file (.npy)."""
        from donglaotts.voices import builtin_id, load_builtin

        voice_id = builtin_id(path)
        if voice_id is not None:
            v = load_builtin(voice_id)
        else:
            if not Path(path).exists():
                load_builtin(str(path))  # raises KeyError that explains what can be given
            v = np.load(str(path)).astype(np.float32)
        return np.ascontiguousarray(v.reshape(1, -1, v.shape[-1]))  # [1, frames, 64]

    # ------------------------------------------------------------------ generation
    def iter_latents(
        self,
        tokens: np.ndarray,
        voice: np.ndarray,
        temp: float,
        eos_threshold: float,
        eos_countdown: int,
        max_frames: int,
        rng: np.random.Generator,
        noises: np.ndarray | None = None,
        state: dict | None = None,
    ):
        """Yields the normalised latent of every frame [64] as it is generated. state["eos"] tells afterwards whether EOS fired.
        `noises` [max_frames, 64] replaces the random noise (parity tests)."""
        state = state if state is not None else {}
        state["eos"] = False
        past = self._empty_past
        px = self.prefix.run(None, {"tokens": tokens, "voice": voice})[0]
        extra = self._head_feeds([voice])
        x = self.bos
        countdown = -1
        std = math.sqrt(temp)
        pos = 0  # tokens in the KV cache = RoPE position of the next one
        for t in range(max_frames):
            noise = (noises[t][None] if noises is not None else std * rng.standard_normal((1, self.ldim))).astype(
                np.float32
            )
            if t == 0:
                outs = self.lm.run(None, {"prefix": px, "latent": x, "noise": noise, **extra, **past})
                pos += px.shape[1] + 1
            else:
                outs = self.lm_fast.run(
                    None,
                    {
                        "latent": x,
                        "noise": noise,
                        **extra,
                        "cos": self._cos[pos : pos + 1],
                        "sin": self._sin[pos : pos + 1],
                        **past,
                    },
                )
                pos += 1
            latent, eos = outs[0], float(outs[1][0])
            past = dict(zip(self._past_names, outs[2:]))
            if eos > eos_threshold and countdown < 0:
                countdown, state["eos"] = eos_countdown, True
            if countdown > 0:
                countdown -= 1
            if countdown == 0:  # the frame on which the countdown expires is not emitted
                return
            yield latent[0]
            x, px = latent, self._no_prefix

    def generate_latents(
        self,
        tokens: np.ndarray,
        voice: np.ndarray,
        temp: float,
        eos_threshold: float,
        eos_countdown: int,
        max_frames: int,
        rng: np.random.Generator,
        noises: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """-> (normalised latents [N, 64], eos_fired)."""
        st: dict = {}
        frames = list(self.iter_latents(tokens, voice, temp, eos_threshold, eos_countdown, max_frames, rng, noises, st))
        return (np.stack(frames) if frames else np.zeros((0, self.ldim), np.float32)), st["eos"]

    # ------------------------------------------------------------------ streaming decoder
    def _init_states(self) -> dict[str, np.ndarray]:
        return {n: np.zeros((1, c, k), np.float32) for n, (c, k) in zip(self._state_names, self._state_shapes)}

    def decode(self, latents: np.ndarray, chunk: int | None = None) -> np.ndarray:
        """Waveform of normalised latents [N, 64] (no fades), decoded chunk by chunk with the stateful decoder."""
        st, parts, chunk = self._init_states(), [], chunk or max(1, len(latents))
        for a in range(0, len(latents), chunk):
            o = self.decoder.run(None, {"latents": latents[None, a : a + chunk].astype(np.float32), **st})
            parts.append(o[0][0, 0])
            st = dict(zip(self._state_names, o[1:]))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def _settings(self, temp, eos_threshold, eos_countdown, max_sec):
        df = self.defaults
        return (
            df["temp"] if temp is None else temp,
            df["eos_threshold"] if eos_threshold is None else eos_threshold,
            min(int(df["eos_countdown"]), DEFAULT_EOS_COUNTDOWN) if eos_countdown is None else eos_countdown,
            int((df["max_sec"] if max_sec is None else max_sec) * self.cfg["frame_rate"]),
        )

    def _pieces(self, text, voice, temp, eos_threshold, eos_countdown, max_frames, seed, chunk, stats):
        """Generator of raw decoded pieces in order. A worker thread owns the decoder state and decodes the frames the main thread has
        generated; the main thread never waits for it until the last frame is out."""
        seed = self.default_seed if seed is None else seed
        t0 = time.perf_counter()
        tokens = self.frontend.encode(text)
        stats["text_sec"] = time.perf_counter() - t0
        q_in: queue.Queue = queue.Queue()
        q_out: queue.Queue = queue.Queue()

        def worker():
            try:
                st = self._init_states()
                while True:
                    item = q_in.get()
                    if item is None:
                        break
                    o = self.decoder.run(None, {"latents": np.stack(item)[None], **st})
                    st = dict(zip(self._state_names, o[1:]))
                    q_out.put(o[0][0, 0])
            except BaseException as exc:  # noqa: BLE001 - handed to the consumer
                q_out.put(exc)
            q_out.put(None)

        th = threading.Thread(target=worker, daemon=True, name="donglaotts-decoder")
        th.start()

        def drain(block: bool):
            while True:
                try:
                    y = q_out.get(block=block)
                except queue.Empty:
                    return
                if isinstance(y, BaseException):
                    raise y
                if y is None:
                    return "end"
                yield y

        buf: list[np.ndarray] = []
        st: dict = {}
        n = sent = 0
        ramp = [self.first_chunk, min(2, chunk)]  # sizes of the first calls, then `chunk`
        try:
            t0 = time.perf_counter()
            for frame in self.iter_latents(
                tokens, voice, temp, eos_threshold, eos_countdown, max_frames, np.random.default_rng(seed), None, st
            ):
                buf.append(frame)
                n += 1
                if len(buf) >= (ramp[sent] if sent < len(ramp) else chunk):
                    q_in.put(buf)
                    buf = []
                    sent += 1
                yield from (y for y in drain(False) if not isinstance(y, str))
            stats["generate_sec"] = time.perf_counter() - t0
            if buf:
                q_in.put(buf)
            q_in.put(None)
            t0 = time.perf_counter()
            while True:
                y = q_out.get()
                if isinstance(y, BaseException):
                    raise y
                if y is None:
                    break
                yield y
            stats["wait_sec"] = time.perf_counter() - t0
            stats.update(frames=n, eos=st["eos"])
        finally:
            q_in.put(None)  # also when the consumer stops early: the worker ends
            th.join(timeout=5)

    def _fade_in(self, wav: np.ndarray, ms: float) -> None:
        n = min(int(self.sample_rate * ms / 1000), len(wav))
        if n > 1:
            wav[:n] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)

    def synthesize(
        self,
        text: str,
        voice: np.ndarray,
        temp: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int | None = None,
        max_sec: float | None = None,
        seed: int | None = None,
    ) -> tuple[np.ndarray, dict]:
        """-> (waveform float32 [n], info: frames, EOS fired, seconds per stage, real-time factor).
        generate_sec = the frame loop (decoding runs in the background meanwhile), wait_sec = decoding left after it."""
        temp, eos_threshold, eos_countdown, max_frames = self._settings(temp, eos_threshold, eos_countdown, max_sec)
        t0 = time.perf_counter()
        stats: dict = {}
        parts = list(
            self._pieces(text, voice, temp, eos_threshold, eos_countdown, max_frames, seed, self.chunk_frames, stats)
        )
        if stats["frames"] < 2:
            return np.zeros(0, np.float32), dict(frames=stats["frames"], eos=stats["eos"], audio_sec=0.0)
        wav = np.concatenate(parts).astype(np.float32)
        self._fade_in(wav, self.defaults["fade_in_ms"])
        n = int(self.sample_rate * self.defaults["fade_out_ms"] / 1000)
        if 1 < n <= len(wav):
            wav[-n:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, n)))
        total = time.perf_counter() - t0
        sec = len(wav) / self.sample_rate
        return wav, dict(
            stats,
            audio_sec=sec,
            total_sec=total,
            rtf=total / sec,
            ms_per_frame=1000 * stats["generate_sec"] / stats["frames"],
            decode_sec=stats["wait_sec"],
        )

    # ------------------------------------------------------------------ batch
    def _batch_sessions(self):
        """The batch backbone graph (lm_batch.onnx) and a 1-thread decoder session, loaded on the first synthesize_batch call.
        The decoder is NOT batched: measured 3-4 ms per frame-row with a batched graph (its convolutions do not gain from a batch axis) against
        0.6-1.2 ms when whole rows are decoded by the single-row graph on several threads at once."""
        if getattr(self, "_lm_b", None) is None:
            if not (self.dir / "lm_batch.onnx").exists():
                raise FileNotFoundError("lm_batch.onnx not found: re-export with `donglaotts export-onnx`")
            self._lm_b = self._session("lm_batch.onnx", self.lm_threads)
            self._dec_1t = self._session("decoder_stream.onnx", 1)
        return self._lm_b, self._dec_1t

    def synthesize_batch(
        self,
        texts: list[str],
        voices: np.ndarray | list[np.ndarray],
        temp: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int | None = None,
        max_sec: float | None = None,
        seed: int | None = None,
        decode_chunk: int = 8,
        _latents_out: list | None = None,
    ) -> list[tuple[np.ndarray, dict]]:
        """Several utterances in ONE backbone pass per frame (throughput mode). `voices`: one prompt for all texts or one per
        text. Row i uses the random seed `seed + i`, so it equals `synthesize(texts[i], voice_i, seed=seed + i)` up to float rounding.
        Rows of different length are left-padded and masked; a row that has finished leaves the batch. Returns one (wav, info) per text.
        To receive the audio while it is generated use `stream_batch` (this method is built on it)."""
        n = len(texts)
        parts: list[list[np.ndarray]] = [[] for _ in range(n)]
        info: dict = {}
        stream = self.stream_batch(
            texts,
            voices,
            temp,
            eos_threshold,
            eos_countdown,
            max_sec,
            seed,
            chunk_frames=decode_chunk,
            first_frames=decode_chunk,
            _info=info,
            _latents_out=_latents_out,
        )
        for i, piece, _last in stream:
            if len(piece):
                parts[i].append(piece)
        res = []
        for i in range(n):
            wav = np.concatenate(parts[i]) if parts[i] else np.zeros(0, np.float32)
            res.append(
                (
                    wav,
                    dict(
                        frames=int(info["frames"][i]),
                        eos=bool(info["eos"][i]),
                        audio_sec=len(wav) / self.sample_rate,
                        batch=n,
                        total_sec=info["total_sec"],
                        generate_sec=info["generate_sec"],
                        decode_sec=info["decode_sec"],
                    ),
                )
            )
        return res

    def stream_batch(
        self,
        texts: list[str],
        voices: np.ndarray | list[np.ndarray],
        temp: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int | None = None,
        max_sec: float | None = None,
        seed: int | None = None,
        chunk_frames: int | None = None,
        first_frames: int = 1,
        _info: dict | None = None,
        _latents_out: list | None = None,
    ):
        """Batch generation with streaming: a generator of `(i, piece, last)`. `piece` is float32 audio (24 kHz) of text i; `last` is True on
        the final piece of that text (which may be empty). Pieces of different texts interleave in the order they are decoded, and the
        pieces of one text joined equal what `synthesize_batch` returns. The first piece of a text holds `first_frames` frames (80 ms each,
        default 1: lowest latency), the next ones `chunk_frames` (default 4). Decoding runs on worker threads while the backbone generates
        the next frames, so streaming costs no throughput. Row i uses the seed `seed + i`. Stop iterating to cancel the rest."""
        n = len(texts)
        if n == 0:
            return
        lm, dec = self._batch_sessions()
        voices = [voices] * n if isinstance(voices, np.ndarray) else list(voices)
        if len(voices) != n:
            raise ValueError("need one voice per text (or a single voice)")
        temp, eos_threshold, eos_countdown, max_frames = self._settings(temp, eos_threshold, eos_countdown, max_sec)
        chunk = chunk_frames or self.chunk_frames
        t_start = time.perf_counter()
        # --- prefill inputs: per-row prefix [1, Tp_b, d] -> left-padded [B, Tp, d]
        px = [
            self.prefix.run(None, {"tokens": self.frontend.encode(t), "voice": v.reshape(1, -1, self.ldim)})[0]
            for t, v in zip(texts, voices)
        ]
        extra = self._head_feeds(voices)
        tps = np.array([p.shape[1] for p in px])
        tp = int(tps.max())
        pad = tp - tps  # padded positions of every row
        prefix = np.zeros((n, tp, self.d_model), np.float32)
        for i, p in enumerate(px):
            prefix[i, pad[i] :] = p[0]
        tq = tp + 1
        idx = np.arange(tq)[None]  # [1, Tq]
        pos = np.maximum(idx - pad[:, None], 0)  # rope position of every query (pads are masked anyway)
        cos, sin = self._cos[pos][:, :, 0, 0][:, None], self._sin[pos][:, :, 0, 0][:, None]  # [B, 1, Tq, D]
        key_ok = idx >= pad[:, None]  # [B, Tk] real keys
        allow = (idx[:, None, :] <= idx[:, :, None]) & key_ok[:, None, :]  # [B, Tq(query), Tk]: causal and not padded
        bias = np.where(allow, 0.0, -1e9).astype(np.float32)[:, None]
        past = {nm: np.zeros((n, self.heads, 0, self.head_dim), np.float32) for nm in self._past_names}
        seed = self.default_seed if seed is None else seed
        rngs = [np.random.default_rng(seed + i) for i in range(n)]
        std = math.sqrt(temp)
        alive = np.arange(n)  # original row index of every row still in the batch
        x = np.repeat(self.bos, n, axis=0)
        countdown = np.full(n, -1)
        eos_fired = np.zeros(n, bool)
        frames: list[list[np.ndarray]] = [[] for _ in range(n)]
        row_pos = tps + 1  # tokens in each row's cache

        # --- decoder workers: worker w owns the decoder state of the rows r with r % n_work == w, so every row's chunks are decoded in order
        n_work = max(1, min(self.threads, n))
        inq: list[queue.Queue] = [queue.Queue() for _ in range(n_work)]
        outq: queue.Queue = queue.Queue()
        hold = int(self.sample_rate * self.defaults["fade_out_ms"] / 1000)

        def worker(w: int) -> None:
            rows: dict[int, list] = {}
            try:
                while True:
                    item = inq[w].get()
                    if item is None:
                        return
                    r, lat, last = item
                    if r not in rows:
                        zero = {
                            nm: np.zeros((1, c, k), np.float32)
                            for nm, (c, k) in zip(self._state_names, self._state_shapes)
                        }
                        rows[r] = [
                            zero,
                            np.zeros(0, np.float32),
                            True,
                            0,
                        ]  # state, held-back tail, first piece, frames so far
                    st = rows[r]
                    if len(lat):
                        o = dec.run(None, {"latents": lat[None], **st[0]})
                        st[0] = dict(zip(self._state_names, o[1:]))
                        y = o[0][0, 0].astype(np.float32)
                        st[3] += len(lat)
                        if st[2]:
                            self._fade_in(y, self.defaults["fade_in_ms"])
                            st[2] = False
                        buf = np.concatenate([st[1], y])
                        if len(buf) > hold:  # the last `hold` samples wait until the end of the utterance is known
                            outq.put((r, buf[:-hold] if hold else buf, False))
                            buf = buf[-hold:] if hold else buf[:0]
                        st[1] = buf
                    if last:
                        tail = st[1]
                        if st[3] >= 2 and len(tail):
                            if 1 < hold <= len(tail):
                                tail[-hold:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, hold)))
                            outq.put((r, tail, True))
                        else:
                            outq.put((r, np.zeros(0, np.float32), True))
                        del rows[r]
            except BaseException as exc:  # handed to the consumer, which raises it
                outq.put(exc)

        threads = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(n_work)]
        for th in threads:
            th.start()
        pending: list[list[np.ndarray]] = [[] for _ in range(n)]
        started = [False] * n  # a first piece has been sent to the decoder
        ended = [False] * n
        got_last = 0

        def send(r: int, last: bool) -> None:
            lat = np.stack(pending[r]) if pending[r] else np.zeros((0, self.ldim), np.float32)
            pending[r] = []
            started[r], ended[r] = True, last
            inq[r % n_work].put((r, lat, last))

        def drain(block: bool = False) -> list:
            nonlocal got_last
            got = [outq.get()] if block else []
            while True:
                try:
                    got.append(outq.get_nowait())
                except queue.Empty:
                    break
            for item in got:
                if isinstance(item, BaseException):
                    raise item
                got_last += bool(item[2])
            return got

        gen_sec = dec_sec = 0.0
        try:
            t0 = time.perf_counter()
            for t in range(max_frames):
                noise = np.stack([std * rngs[r].standard_normal(self.ldim) for r in alive]).astype(np.float32)
                feeds = {"prefix": prefix, "latent": x, "noise": noise, "cos": cos, "sin": sin, "bias": bias}
                outs = lm.run(None, {**feeds, **extra, **past})
                latent, eos = outs[0], outs[1]
                past = dict(zip(self._past_names, outs[2:]))
                keep = np.ones(len(alive), bool)
                for j, r in enumerate(alive):
                    if eos[j] > eos_threshold and countdown[r] < 0:
                        countdown[r], eos_fired[r] = eos_countdown, True
                    if countdown[r] > 0:
                        countdown[r] -= 1
                    if countdown[r] == 0:
                        keep[j] = False  # the frame on which the countdown expires is not emitted
                        send(int(r), True)
                    else:
                        frames[r].append(latent[j])
                        pending[r].append(latent[j])
                        if len(pending[r]) >= (chunk if started[r] else first_frames):
                            send(int(r), False)
                yield from ((i, p, last) for i, p, last in drain())
                if t + 1 == max_frames or not keep.any():
                    break
                if not keep.all():  # drop the finished rows from every batched array
                    ids = np.nonzero(keep)[0]
                    alive, latent, key_ok, row_pos = alive[ids], latent[ids], key_ok[ids], row_pos[ids]
                    past = {k: v[ids] for k, v in past.items()}
                    extra = {k: v[ids] for k, v in extra.items()}
                # next step: one new token per row
                x = latent
                prefix = np.zeros((len(alive), 0, self.d_model), np.float32)
                cos, sin = self._cos[row_pos], self._sin[row_pos]  # [B, 1, 1, D]
                row_pos = row_pos + 1
                key_ok = np.concatenate([key_ok, np.ones((len(alive), 1), bool)], axis=1)
                bias = np.where(key_ok, 0.0, -1e9).astype(np.float32)[:, None, None, :]
            for r in range(n):
                if not ended[r]:
                    send(r, True)
            gen_sec = time.perf_counter() - t0
            t1 = time.perf_counter()
            while got_last < n:
                yield from ((i, p, last) for i, p, last in drain(block=True))
            dec_sec = time.perf_counter() - t1
        finally:
            for q in inq:
                q.put(None)
        lens = np.array([len(f) for f in frames])
        if _latents_out is not None:
            _latents_out.extend(np.stack(f) if f else np.zeros((0, self.ldim), np.float32) for f in frames)
        if _info is not None:
            _info.update(
                frames=lens,
                eos=eos_fired,
                total_sec=time.perf_counter() - t_start,
                generate_sec=gen_sec,
                decode_sec=dec_sec,
            )

    def stream(
        self,
        text: str,
        voice: np.ndarray,
        temp: float | None = None,
        eos_threshold: float | None = None,
        eos_countdown: int | None = None,
        max_sec: float | None = None,
        seed: int | None = None,
        chunk_frames: int | None = None,
    ):
        """Generator of float32 audio pieces while the frames are being generated (a piece = whatever the decoder has finished: `chunk_frames`
        frames of 80 ms each, default 4). The concatenation equals `synthesize` bit for bit. The last `fade_out_ms` are held back until the
        end is known. One call = one utterance of at most `max_sec` (20 s); use stream_long for longer texts."""
        temp, eos_threshold, eos_countdown, max_frames = self._settings(temp, eos_threshold, eos_countdown, max_sec)
        hold = int(self.sample_rate * self.defaults["fade_out_ms"] / 1000)
        tail, first, stats = np.zeros(0, np.float32), True, {}
        for y in self._pieces(
            text, voice, temp, eos_threshold, eos_countdown, max_frames, seed, chunk_frames or self.chunk_frames, stats
        ):
            y = y.astype(np.float32)
            if first:
                self._fade_in(y, self.defaults["fade_in_ms"])
                first = False
            buf = np.concatenate([tail, y])
            if len(buf) > hold:
                yield buf[:-hold] if hold else buf
                buf = buf[-hold:] if hold else buf[:0]
            tail = buf
        if len(tail) and stats.get("frames", 0) >= 2:
            if 1 < hold <= len(tail):
                tail[-hold:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, hold)))
            yield tail

    # ------------------------------------------------------------------ long texts
    @staticmethod
    def split_text(text: str, max_chars: int = 180) -> list[str]:
        """Sentences for stream_long (one chunk per sentence; see `donglaotts.text.split_chunks`)."""
        return split_text(text, max_chars)

    def stream_long(
        self,
        text: str,
        voice: np.ndarray,
        pause_ms: float | None = None,
        seed: int | None = None,
        pauses: dict[str, float] | None = None,
        **kw,
    ):
        """Audio pieces for a text of any length: it is split into sentences (split_text), each is generated with the same voice prompt
        (seed + index) and streamed as soon as its first frames are decoded. Silence separates the sentences: by punctuation (default 0.7 s after a
        line break, 0.4 s after a sentence, 0.22 s after a comma where a long sentence is cut): `pauses={"sentence": 500}` (ms)
        changes some of them, `pause_ms` is the same silence after every one."""
        if isinstance(text, Phonemes):  # a phoneme string is one utterance: no splitting
            yield from self.stream(text, voice, seed=seed, **kw)
            return
        pauses = check_pauses(pauses)
        seed = self.default_seed if seed is None else seed
        chunks = split_chunks(text)
        for i, (sentence, _boundary) in enumerate(chunks):
            n = int(self.sample_rate * pause_after(chunks[i - 1][1], pause_ms, pauses) / 1000) if i else 0
            if n:
                yield np.zeros(n, np.float32)
            yield from self.stream(sentence, voice, seed=seed + i, **kw)

    def synthesize_long(self, text: str, voice: np.ndarray, **kw) -> np.ndarray:
        return np.concatenate(list(self.stream_long(text, voice, **kw)) or [np.zeros(0, np.float32)])

    def save(self, path: str | Path, wav: np.ndarray) -> None:
        sf.write(str(path), np.clip(wav, -1, 1), self.sample_rate, subtype="PCM_16")
