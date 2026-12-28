"""FastAPI application: web UI at `/`, REST API at `/api/*`, OpenAI-style `/v1/audio/speech`.

donglaotts serve [--weights weights/v1 | OWNER/DongLao-TTS-v1] [--variants student,onnx,gguf-f16] [--port 8000]
(default: weights/v1 if it exists, else the Hugging Face repo DongLao/DongLao-TTS-v1; each model downloads on first use)
"""

import io
import ipaddress
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from donglaotts import __version__, audio_fx, superres
from donglaotts import voices as presets_mod
from donglaotts.inference import VARIANTS, DongLaoTTS, pytorch_dir
from donglaotts.lexicon import Lexicon, get_lexicon, lexicon_path, set_lexicon
from donglaotts.resample import MAX_RATE, MIN_RATE
from donglaotts.serve import backends
from donglaotts.serve.store import OutputStore
from donglaotts.text import MAX_PAUSE_MS, PAUSE_MS, Phonemes, phonemize

logger = logging.getLogger("donglaotts.serve")
STATIC = Path(__file__).parent / "static"
FORMATS = {
    "wav": ("audio/wav", "WAV", "PCM_16"),
    "flac": ("audio/flac", "FLAC", "PCM_16"),
    "mp3": ("audio/mpeg", "MP3", "MPEG_LAYER_III"),  # needs libsndfile >= 1.1 (bundled with the soundfile wheels)
}
MP3_QUALITY = 0.2  # LAME VBR, 0 = best ... 1 = smallest; measured about 75 kbps on 24 kHz speech


def available_formats() -> list[str]:
    """The output formats this machine can encode (MP3 needs libsndfile >= 1.1)."""
    have = sf.available_formats()
    return [f for f, (_, container, _) in FORMATS.items() if container in have]


_NAME = re.compile(r"^[\w\-. ]{1,64}$", re.UNICODE)


class Engine:
    """Loads models lazily (one per variant) and keeps the voice library."""

    def __init__(
        self,
        weights: str,
        variants: list[str],
        device: str | None,
        voices_dir: Path,
        preload: bool,
        remote: str | None = None,
        sources: dict[str, tuple[str, str | None, str]] | None = None,
    ):
        self.weights, self.device, self.remote = weights, device, remote
        # model id -> (release folder, repo, model name inside the release); several releases can be served at once
        self.sources = sources or {v: (weights, remote, v) for v in variants}
        self.variants = variants
        self.voices_dir = voices_dir
        voices_dir.mkdir(parents=True, exist_ok=True)
        self._models: dict = {}
        self._latents: dict = {}
        self._voice_lock = threading.Lock()
        self._phases: dict[str, str] = {}
        self._lock = threading.Lock()
        if preload:
            self.model(variants[0])  # the others load on first use (each one costs memory)

    def prepare(self, variant: str) -> None:
        """Download (if needed) and load `variant` in the background; returns at once. Used when a model is picked in the UI."""
        if variant not in self.variants:
            raise HTTPException(400, f"model {variant!r} is not enabled (enabled: {self.variants})")
        if variant in self._models or self._phases.get(variant) in ("downloading", "loading"):
            return

        def work() -> None:
            try:
                self.model(variant)
            except Exception:  # the phase is already "error"; the next Generate retries
                logger.exception("cannot prepare %s", variant)

        threading.Thread(target=work, name=f"prepare-{variant}", daemon=True).start()

    def model_status(self, variant: str) -> dict[str, str]:
        """Non-blocking snapshot, even while model() holds the loader lock."""
        model = self._models.get(variant)
        if model is not None:
            return {"state": "ready", "device": str(model.device)}
        release, remote, name = self.sources[variant]
        device = "cpu"
        if name in VARIANTS:
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        state = self._phases.get(variant)
        if not state:
            missing = backends.needs_download(Path(release), remote, name)
            state = "not_downloaded" if missing else "unloaded"
        return {"state": state, "device": str(device)}

    def model(self, variant: str):
        if variant not in self.variants:
            raise HTTPException(400, f"model {variant!r} is not enabled (enabled: {self.variants})")
        with self._lock:
            if variant not in self._models:
                logger.info("loading %s ...", variant)
                try:
                    weights, remote, name = self.sources[variant]
                    release = Path(weights)
                    if backends.needs_download(release, remote, name):
                        self._phases[variant] = "downloading"
                        backends.fetch(release, remote, name)
                    self._phases[variant] = "loading"
                    if name in VARIANTS:
                        self._models[variant] = DongLaoTTS.from_pretrained(weights, variant=name, device=self.device)
                    else:
                        self._models[variant] = backends.load(weights, name, remote)
                except Exception as exc:
                    self._phases[variant] = "error"
                    if isinstance(exc, (RuntimeError, OSError, ImportError)):
                        raise HTTPException(500, f"cannot load {variant}: {exc}") from exc
                    raise
                else:
                    self._phases.pop(variant, None)
            return self._models[variant]

    # voices: <name>.wav (the reference clip, for preview) -- the latents are re-encoded per model on demand
    def voice_names(self) -> list[str]:
        return sorted(p.stem for p in self.voices_dir.glob("*.wav"))

    # preset voices (donglaotts.voices): packaged latents; only the region label is editable (stored next to the saved voices)
    @property
    def _regions_file(self) -> Path:
        return self.voices_dir / "_preset_regions.json"

    def preset_regions(self) -> dict[str, str]:
        try:
            return json.loads(self._regions_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def set_preset_region(self, voice_id: str, region: str) -> None:
        with self._lock:
            data = self.preset_regions()
            if region:
                data[voice_id] = region
            else:
                data.pop(voice_id, None)
            self._regions_file.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def save_voice(self, name: str, wav: np.ndarray, sr: int) -> None:
        with self._voice_lock:
            self.forget_voice(name)
            sf.write(str(self.voices_dir / f"{name}.wav"), wav, sr, subtype="PCM_16")

    def rename_voice(self, name: str, new_name: str) -> None:
        with self._voice_lock:
            source = self.voice_path(name)
            if name == new_name:
                return
            target = self.voices_dir / f"{new_name}.wav"
            if target.exists() or target.is_symlink():
                raise HTTPException(409, "voice name already exists")
            # Cached encodings use the filename as their key. Rebuild lazily under the new name.
            self.forget_voice(new_name)
            self.forget_voice(name)
            source.rename(target)

    def delete_voice(self, name: str) -> None:
        with self._voice_lock:
            self.voice_path(name).unlink()
            self.forget_voice(name)

    def saved_latents(self, model, name: str):
        with self._voice_lock:
            return self._saved_latents(model, name)

    def _saved_latents(self, model, name: str):
        """Voice prompt latents of a saved voice, encoded once per model family and kept (memory + `<voices>/_latents/*.npy`), so the
        same voice is not re-encoded for every request; a re-uploaded voice (new file time) is encoded again."""
        wav_path = self.voice_path(name)
        torch_family = isinstance(model, DongLaoTTS)
        family = "torch" if torch_family else "onnx"
        if getattr(model, "speaker_voice", False):  # v2 voices carry a speaker embedding: cached apart from v1 ones
            family += "-v2"
        stamp = wav_path.stat().st_mtime_ns
        key = (family, name)
        hit = self._latents.get(key)
        if hit is None or hit[0] != stamp:
            cache = self.voices_dir / "_latents" / f"{name}.{family}.npy"
            arr = None
            if cache.is_file() and cache.stat().st_mtime_ns >= stamp:
                try:
                    arr = np.load(cache)
                except (OSError, ValueError):
                    arr = None
            if arr is None:
                wav, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
                out = model.encode_voice(wav.mean(1), sample_rate=sr)
                arr = (out.detach().cpu().numpy() if torch_family else np.asarray(out)).astype(np.float32)
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache, arr)
                except OSError as exc:  # read-only voices folder: keep it in memory only
                    logger.warning("cannot cache the encoded voice %r: %s", name, exc)
            hit = self._latents[key] = (stamp, arr)
        arr = hit[1]
        return torch.from_numpy(arr).to(model.device) if torch_family else arr

    def forget_voice(self, name: str) -> None:
        for fam in ("torch", "onnx", "torch-v2", "onnx-v2"):
            self._latents.pop((fam, name), None)
            (self.voices_dir / "_latents" / f"{name}.{fam}.npy").unlink(missing_ok=True)

    def voice_path(self, name: str) -> Path:
        if not _NAME.fullmatch(name):
            raise HTTPException(400, "invalid voice name")
        p = self.voices_dir / f"{name}.wav"
        if not p.exists():
            raise HTTPException(404, f"voice {name!r} not found")
        return p


MAX_UPLOAD_SECONDS = 120  # a compressed file can decode to hours of audio: refuse before decoding
MAX_UPLOAD_SAMPLES = 48_000_000  # frames x channels (120 s of 192 kHz stereo is 46 M)


def _local_host(host: str) -> bool:
    """A Host header that a foreign web page cannot forge by DNS rebinding: an IP address, a name without a dot
    ("localhost", a LAN machine name), `*.localhost`, or a name listed in DONGLAOTTS_ALLOWED_HOSTS (comma list)."""
    try:
        name = (urlsplit(f"//{host}").hostname or "").rstrip(".")
    except ValueError:
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    allowed = {h.strip().lower() for h in os.environ.get("DONGLAOTTS_ALLOWED_HOSTS", "").split(",") if h.strip()}
    return bool(name) and ("." not in name or name.endswith(".localhost") or name in allowed)


def _decode_upload(data: bytes) -> tuple[np.ndarray, int]:
    try:
        meta = sf.info(io.BytesIO(data))
        if not MIN_RATE <= meta.samplerate <= MAX_RATE:
            raise HTTPException(400, f"reference sample rate must be {MIN_RATE}-{MAX_RATE} Hz")
        if meta.frames * meta.channels > MAX_UPLOAD_SAMPLES:
            raise HTTPException(413, "reference audio too large once decoded")
        if meta.frames > MAX_UPLOAD_SECONDS * meta.samplerate:
            raise HTTPException(413, f"reference audio longer than {MAX_UPLOAD_SECONDS} s")
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"cannot read the reference audio ({exc}); use wav, flac or ogg") from exc
    return wav.mean(1), sr


def create_app(
    weights: str | None = None,
    variants: list[str] | None = None,
    device: str | None = None,
    voices_dir: str = "voices",
    api_key: str | None = None,
    max_chars: int = 2000,
    max_upload_mb: float = 10.0,
    preload: bool = False,
    outputs_dir: str = "outputs",
    max_outputs: int = 1000,
    lexicon: str | None = None,
    audiosr: str | None = None,
) -> FastAPI:
    # the first release keeps the plain ids ("student", "onnx"); the others are "student@v2", ...
    sources: dict[str, tuple[str, str | None, str]] = {}
    labels: dict[str, str] = {}
    found = backends.resolve_all(weights)
    for i, (tag, release, remote) in enumerate(found):
        names = backends.model_labels(release, remote)
        for name in backends.available(release, remote) or (["student"] if len(found) == 1 else []):
            model_id = name if i == 0 else f"{name}@{tag}"
            sources[model_id] = (str(release), remote, name)
            labels[model_id] = names[name]
    weights, remote = str(found[0][1]), found[0][2]
    present = list(sources)
    if variants:  # a plain name such as "onnx" means that model of every release
        variants = [m for v in variants for m in ([x for x, src in sources.items() if v in (x, src[2])] or [v])]
    variants = list(dict.fromkeys(variants or present))
    for v in variants:
        name = v.split("@")[0]
        if name not in backends.ALL_MODELS:
            raise ValueError(f"unknown model {v!r} (one of {list(backends.ALL_MODELS)})")
        if v not in present:
            hint = (
                "the C++ runtime is not found: build it (cd cpp && tools/build.sh native, or scripts/install_server.sh) "
                "or set DONGLAOTTS_CPP"
                if name.startswith("gguf-") and backends.cpp_files() is None
                else "download it with donglaotts download"
            )
            raise ValueError(f"model {v!r} is not available from {weights!r} (found: {present}); {hint}")
    api_key = api_key or os.environ.get("DONGLAOTTS_API_KEY") or None
    engine = Engine(weights, variants, device, Path(voices_dir), preload, remote, sources)
    app = FastAPI(title="DongLao-TTS", version=__version__, docs_url="/docs", redoc_url=None)
    app.state.engine = engine
    try:
        store = OutputStore(outputs_dir or None, max_outputs)  # every generated audio is kept here ("" = off)
    except OSError as exc:  # read-only folder, no permission: the server still works, it just keeps nothing
        logger.warning("cannot use --outputs-dir %r (%s): generated audio will not be kept", outputs_dir, exc)
        store = OutputStore(None)
    app.state.store = store
    if lexicon:
        set_lexicon(lexicon)  # the file is read again whenever it changes

    def auth(request: Request):
        if api_key is None:
            return
        got = request.headers.get("authorization", "")
        if not secrets.compare_digest(got.encode(), f"Bearer {api_key}".encode()):
            raise HTTPException(401, "missing or wrong API key (Authorization: Bearer <key>)")

    protected = [Depends(auth)]

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        """A web page of another site must not be able to drive a local server (CSRF / DNS rebinding): requests that
        carry an Origin different from the Host they were sent to are refused. API clients (curl, SDKs) send no Origin."""
        if api_key is None and not _local_host(request.headers.get("host", "")):  # DNS rebinding: Origin == Host there
            return JSONResponse(
                {"error": "unknown Host: set --api-key, or list the name in DONGLAOTTS_ALLOWED_HOSTS"}, status_code=403
            )
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > (max_upload_mb + 1) * 2**20:
            return JSONResponse({"error": f"request larger than {max_upload_mb} MB"}, status_code=413)
        origin = request.headers.get("origin")
        if origin and origin != "null" and urlsplit(origin).netloc != request.headers.get("host", ""):
            return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
        if origin == "null":
            return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def revalidate_ui(request: Request, call_next):
        """The page, app.js and app.css change together; a browser that kept an old copy of one of them breaks the UI, so they
        are always revalidated (cheap: the server answers 304 when nothing changed)."""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def voice_latents(model: DongLaoTTS, voice: str | None, data: bytes | None):
        if data is not None:
            wav, sr = _decode_upload(data)
            return model.encode_voice(wav, sample_rate=sr)
        if voice:
            # a built-in voice is just its id ("bich-tinh"); a saved voice of the same name wins; the old "preset:<id>" form still works
            builtin = (
                voice[7:]
                if voice.startswith("preset:")
                else voice
                if voice not in engine.voice_names() and presets_mod.has_voice(voice)
                else None
            )
            if builtin is not None:
                try:
                    arr = presets_mod.load_builtin(builtin, speaker=getattr(model, "speaker_voice", False))
                except KeyError as exc:
                    raise HTTPException(404, str(exc.args[0])) from exc
                return torch.from_numpy(arr) if isinstance(model, DongLaoTTS) else arr
            return engine.saved_latents(model, voice)
        raise HTTPException(400, "give a reference voice: a saved voice name or an uploaded audio file")

    def run_tts(
        variant,
        text,
        voice,
        data,
        fmt,
        phonemes=False,
        lang="auto",
        speed=1.0,
        pitch=0.0,
        volume=1.0,
        sample_rate=None,
        **kw,
    ):
        text = (text or "").strip()
        if not text:
            raise HTTPException(400, "text is empty")
        if len(text) > max_chars:
            raise HTTPException(413, f"text is {len(text)} characters, the limit is {max_chars}")
        if fmt not in FORMATS or fmt not in available_formats():
            raise HTTPException(400, f"format must be one of {available_formats()}")
        if lang not in ("auto", "vi", "en"):
            raise HTTPException(400, "lang must be auto, vi or en")
        if sample_rate not in (None, 24000, 48000):
            raise HTTPException(
                400, "sample_rate must be 24000 (the model's own output) or 48000 (bandwidth extension)"
            )
        model = engine.model(variant)
        t0 = time.perf_counter()
        try:
            if not phonemes and lang != "auto":
                text, phonemes = str(phonemize(text, lang)), True
            latents = voice_latents(model, voice, data)
            result = model.synthesize(
                Phonemes(text) if phonemes else text, latents, **{k: v for k, v in kw.items() if v is not None}
            )
            audio = audio_fx.apply(result.audio, result.sample_rate, speed=speed, pitch=pitch, volume=volume)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        out_sr = result.sample_rate
        if sample_rate == 48000:
            try:
                audio = np.clip(superres.load(audiosr).upsample(audio, out_sr), -1.0, 1.0)
                out_sr = superres.SAMPLE_RATE_OUT
            except ImportError as exc:
                raise HTTPException(501, str(exc)) from exc
            except (OSError, FileNotFoundError) as exc:  # the model could not be downloaded or read
                raise HTTPException(503, f"48 kHz model unavailable: {exc}") from exc
        buf = io.BytesIO()
        mime, container, subtype = FORMATS[fmt]
        extra = {"bitrate_mode": "VARIABLE", "compression_level": MP3_QUALITY} if fmt == "mp3" else {}
        sf.write(buf, audio, out_sr, format=container, subtype=subtype, **extra)
        seconds = audio.size / out_sr
        headers = {
            "X-Audio-Seconds": f"{seconds:.2f}",
            "X-Sample-Rate": str(out_sr),
            "X-EOS-Fired": str(result.eos_fired).lower(),
            "X-Chunks": str(result.chunks),
        }
        try:
            saved = store.save(
                buf.getvalue(),
                fmt,
                {
                    "text": text,
                    "voice": voice if voice else "upload",
                    "model": variant,
                    "model_label": labels[variant],
                    "lang": lang,
                    "phonemes": bool(phonemes),
                    "seconds": round(seconds, 2),
                    "sample_rate": out_sr,
                    "took": round(time.perf_counter() - t0, 2),
                    "settings": {
                        "speed": speed,
                        "pitch": pitch,
                        "volume": volume,
                        **{k: v for k, v in kw.items() if v is not None},
                    },
                },
            )
        except OSError as exc:  # disk full, folder removed: the audio is still returned
            logger.warning("could not keep the generated audio: %s", exc)
            saved = None
        if saved:
            headers["X-Output-Id"] = saved
        return Response(buf.getvalue(), media_type=mime, headers=headers)

    # ------------------------------------------------------------------ pages and info
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        # app.js / app.css are requested as `?v=<their file time>`: when they change the URL changes, so a browser can never run
        # an old script against a new page (that left the UI empty), whatever it cached before
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for name in ("app.js", "app.css"):
            v = (STATIC / name).stat().st_mtime_ns // 1000
            html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={v}"')
        return HTMLResponse(html)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # css, js, logo (no secrets here)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/info", dependencies=protected)
    def info():
        from donglaotts.utils.config import load_config

        cfgs = {}
        for v, (release, _, name) in sources.items():
            try:
                c = load_config(
                    pytorch_dir(release) / ("teacher" if name == "teacher" else "student") / "config.yaml",
                    assets_dir=pytorch_dir(release),
                )
                temp, cfg_, eos = c.default_temperature, c.default_cfg_coef, c.default_eos_threshold
            except FileNotFoundError:  # no PyTorch part on disk: the documented defaults
                temp, cfg_, eos = 0.7, 1.0, -4.0
            cfgs[v] = {
                "enabled": v in variants,
                "loaded": v in engine._models,
                "label": labels[v],
                "recommended": name == backends.RECOMMENDED,
                "temperature": temp,
                "cfg": cfg_ if name in VARIANTS else None,
                "eos_threshold": eos,
            }
        return {
            "version": __version__,
            "sample_rate": 24000,
            "sample_rates": [24000, 48000],
            "formats": available_formats(),
            "sr48": superres.available(),
            "max_chars": max_chars,
            "auth": api_key is not None,
            "models": cfgs,
            "default_variant": variants[0],
            "pauses_ms": PAUSE_MS,
            "max_pause_ms": MAX_PAUSE_MS,
            "outputs": store.enabled,
        }

    @app.post("/api/models/{variant}/load", status_code=202, dependencies=protected)
    def load_model(variant: str):
        """Start downloading/loading a model in the background (progress: /api/system -> models[variant].state)."""
        engine.prepare(variant)
        return engine.model_status(variant)

    @app.get("/api/system", dependencies=protected)
    def system():
        """Where the model runs and how loaded the machine is (for the web UI status panel)."""
        out: dict = {"device": "cpu", "loaded": sorted(engine._models), "cpu_load_pct": None, "ram": None, "gpu": None}
        models = {v: engine.model_status(v) for v in variants}
        out["models"] = models
        # Keep the legacy device field, but report CUDA memory even in a mixed CPU/GPU session.
        dev = torch.device(models[next(iter(engine._models), variants[0])]["device"])
        out["device"] = dev.type
        try:
            out["cpu_load_pct"] = round(100 * os.getloadavg()[0] / (os.cpu_count() or 1), 1)
        except (OSError, AttributeError):
            pass
        try:
            mem = {
                k: int(v.split()[0]) * 1024
                for k, v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
            }
            rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            out["ram"] = {"total": mem["MemTotal"], "used": mem["MemTotal"] - mem["MemAvailable"], "process": rss}
        except (OSError, KeyError, ValueError):
            pass
        cuda = next((m["device"] for m in models.values() if m["device"].startswith("cuda")), None)
        if cuda and torch.cuda.is_available():
            dev = torch.device(cuda)
            try:
                free, total = torch.cuda.mem_get_info(dev)
                out["gpu"] = {
                    "name": torch.cuda.get_device_name(dev),
                    "total": total,
                    "used": total - free,
                    "process": torch.cuda.memory_reserved(dev),
                }
            except RuntimeError:
                # A failed CUDA allocation must not hide the model error from the UI.
                logger.debug("CUDA memory metrics unavailable", exc_info=True)
        return out

    # ------------------------------------------------------------------ voices
    @app.get("/api/voices", dependencies=protected)
    def list_voices():
        return {"voices": engine.voice_names()}

    @app.get("/api/presets", dependencies=protected, include_in_schema=False)  # old name
    @app.get("/api/library", dependencies=protected)
    def list_library():
        """Built-in voices (id, name, gender, lang, region). Use the id as `voice=<id>` in /api/tts; `default` is the voice the UI selects first."""
        return {
            "voices": presets_mod.voices(engine.preset_regions()),
            "regions": presets_mod.REGION_VI,
            "default": presets_mod.DEFAULT_VOICE,
        }

    @app.get("/api/presets/{voice_id}/audio", dependencies=protected, include_in_schema=False)
    @app.get("/api/library/{voice_id}/audio", dependencies=protected)
    def builtin_audio(voice_id: str):
        try:
            return FileResponse(presets_mod.audio_path(voice_id), media_type="audio/mpeg")
        except KeyError as exc:
            raise HTTPException(404, str(exc.args[0])) from exc

    @app.post("/api/presets/{voice_id}/region", dependencies=protected, include_in_schema=False)
    @app.post("/api/library/{voice_id}/region", dependencies=protected)
    def set_builtin_region(voice_id: str, region: str = Form("")):
        """Label a built-in voice as Northern (`bac`), Central (`trung`), Southern (`nam`) or not labelled (empty); stored in the voices folder."""
        if region not in presets_mod.REGIONS:
            raise HTTPException(400, f"region must be one of {list(presets_mod.REGIONS)}")
        if voice_id not in presets_mod.voice_ids():
            raise HTTPException(404, f"unknown built-in voice {voice_id!r}")
        engine.set_preset_region(voice_id, region)
        return {"id": voice_id, "region": region}

    def validated_voice_name(name: str) -> str:
        name = name.strip()
        if name in {".", ".."} or not _NAME.fullmatch(name):
            raise HTTPException(400, "voice name: 1-64 letters, digits, space, - _ .")
        if presets_mod.has_voice(name):  # a built-in voice is used by its id alone, so a saved voice must not hide it
            raise HTTPException(409, f"{name!r} is the id of a built-in voice: choose another name")
        return name

    @app.post("/api/voices", dependencies=protected)
    async def add_voice(name: str = Form(...), file: UploadFile = File(...)):
        name = validated_voice_name(name)
        data = await file.read(int(max_upload_mb * 2**20) + 1)  # never buffer more than the limit
        if len(data) > max_upload_mb * 2**20:
            raise HTTPException(413, f"upload larger than {max_upload_mb} MB")
        wav, sr = _decode_upload(data)
        wav = wav[: int(sr * 12)]  # a prompt uses 5 s; keep a little more for listening
        await run_in_threadpool(engine.save_voice, name, wav, sr)
        return {"name": name, "seconds": round(len(wav) / sr, 2)}

    @app.post("/api/voices/{name}/rename", dependencies=protected)
    def rename_voice(name: str, new_name: str = Form(...)):
        """Rename a saved clip without replacing an existing voice."""
        new_name = validated_voice_name(new_name)
        engine.rename_voice(name, new_name)
        return {"name": new_name}

    @app.delete("/api/voices/{name}", dependencies=protected)
    def delete_voice(name: str):
        engine.delete_voice(name)
        return {"deleted": name}

    @app.get("/api/voices/{name}/audio", dependencies=protected)
    def voice_audio(name: str):
        return FileResponse(engine.voice_path(name), media_type="audio/wav")

    # ------------------------------------------------------------------ synthesis
    @app.post("/api/tts", dependencies=protected)
    async def tts(
        text: str = Form(...),
        voice: str | None = Form(
            None, description="id of a built-in voice (see /api/library) or name of a saved voice"
        ),
        reference: UploadFile | None = File(
            None, description="or a reference clip (wav/flac/ogg), used for this request only"
        ),
        variant: str = Form(None),
        temperature: float | None = Form(None, ge=0.05, le=1.5),
        cfg: float | None = Form(None, ge=1.0, le=4.0),
        seed: int | None = Form(None),
        eos_threshold: float | None = Form(None),
        max_seconds: float | None = Form(None, gt=1, le=30),
        format: str = Form("wav"),
        phonemes: bool = Form(False, description="text is a phoneme string (see /api/phonemize), spoken as it is"),
        lang: str = Form("auto", description="text language for the phonemizer: auto, vi or en"),
        speed: float = Form(1.0, ge=0.5, le=2.0, description="tempo after synthesis (WSOLA), pitch unchanged"),
        pitch: float = Form(
            0.0, ge=-12, le=12, description="pitch shift after synthesis, semitones, duration unchanged"
        ),
        volume: float = Form(1.0, ge=0.0, le=2.0, description="gain after synthesis, peak-limited so it never clips"),
        sample_rate: int = Form(
            24000,
            description="output rate: 24000 (the model's own) or 48000 (bandwidth extension, needs donglaotts[sr])",
        ),
        pause_sentence_ms: float | None = Form(
            None,
            ge=0,
            le=MAX_PAUSE_MS,
            description=f"silence after a sentence in a long text (default {PAUSE_MS['sentence']:g})",
        ),
        pause_paragraph_ms: float | None = Form(
            None, ge=0, le=MAX_PAUSE_MS, description=f"silence after a line break (default {PAUSE_MS['paragraph']:g})"
        ),
        pause_clause_ms: float | None = Form(
            None,
            ge=0,
            le=MAX_PAUSE_MS,
            description=f"silence where a sentence longer than the chunk limit is cut at a comma (default {PAUSE_MS['clause']:g})",
        ),
    ):
        data = None
        if reference is not None and reference.filename:
            data = await reference.read(int(max_upload_mb * 2**20) + 1)
            if len(data) > max_upload_mb * 2**20:
                raise HTTPException(413, f"upload larger than {max_upload_mb} MB")
        return await run_in_threadpool(
            run_tts,
            variant or variants[0],
            text,
            voice,
            data,
            format,
            phonemes=phonemes,
            lang=lang,
            speed=speed,
            pitch=pitch,
            volume=volume,
            sample_rate=sample_rate,
            temperature=temperature,
            cfg=cfg,
            seed=seed,
            eos_threshold=eos_threshold,
            max_seconds=max_seconds,
            pauses={
                k: v
                for k, v in (
                    ("sentence", pause_sentence_ms),
                    ("paragraph", pause_paragraph_ms),
                    ("clause", pause_clause_ms),
                )
                if v is not None
            }
            or None,
        )

    # ------------------------------------------------------------------ what was generated (kept on disk)
    @app.get("/api/outputs", dependencies=protected)
    def list_outputs(limit: int = 100, offset: int = 0):
        """Audio the server generated, newest first, with the text, voice, model and settings of each."""
        limit, offset = min(max(limit, 1), 500), max(offset, 0)
        return {"enabled": store.enabled, "total": store.count(), "items": store.list(limit, offset)}

    @app.get("/api/outputs/{oid}", dependencies=protected)
    def output_meta(oid: str):
        m = store.meta(oid)
        if m is None:
            raise HTTPException(404, "no such output")
        return m

    @app.get("/api/outputs/{oid}/audio", dependencies=protected)
    def output_audio(oid: str):
        p = store.audio_path(oid)
        if p is None:
            raise HTTPException(404, "no such output")
        return FileResponse(p, media_type=FORMATS[p.suffix[1:]][0], filename=f"donglaotts-{oid}{p.suffix}")

    @app.delete("/api/outputs/{oid}", dependencies=protected)
    def delete_output(oid: str):
        if not store.delete(oid):
            raise HTTPException(404, "no such output")
        return {"deleted": oid}

    @app.delete("/api/outputs", dependencies=protected)
    def clear_outputs():
        return {"deleted": store.clear()}

    # ------------------------------------------------------------------ pronunciation dictionary
    @app.get("/api/lexicon", dependencies=protected)
    def get_lexicon_entries():
        """The pronunciation dictionary: word -> replacement text, or /phonemes/ between slashes (see donglaotts.lexicon)."""
        p = lexicon_path()
        try:
            entries = dict(get_lexicon().entries)
        except ValueError as exc:  # the file was edited by hand and is not valid
            raise HTTPException(500, str(exc)) from exc
        return {"entries": entries, "path": str(p) if p else None}

    class LexiconBody(BaseModel):
        entries: dict[str, str]

    @app.put("/api/lexicon", dependencies=protected)
    def put_lexicon(body: LexiconBody):
        """Replace the whole dictionary; it applies to the next request."""
        p = lexicon_path()
        if p is None:
            raise HTTPException(409, "the dictionary is set in code, not in a file")
        if len(body.entries) > 5000:
            raise HTTPException(413, "at most 5000 entries")
        try:
            lex = Lexicon(body.entries)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        lex.save(p)
        return {"entries": lex.entries, "path": str(p)}

    @app.post("/api/phonemize", dependencies=protected)
    async def phonemize_text(text: str = Form(...), lang: str = Form("auto")):
        """The phonemes the model reads for `text`: correct them, then send them to /api/tts with phonemes=true."""
        if lang not in ("auto", "vi", "en"):
            raise HTTPException(400, "lang must be auto, vi or en")
        return {"phonemes": str(await run_in_threadpool(phonemize, text.strip(), lang))}

    class SpeechRequest(BaseModel):
        model: str = Field("student", description="a model id of /api/info: student, teacher, onnx, gguf-f16, ...")
        input: str
        voice: str = Field(description="id of a built-in voice, or name of a saved voice")
        response_format: str = "wav"
        speed: float = Field(1.0, ge=0.5, le=2.0)
        seed: int | None = None
        sample_rate: int = Field(24000, description="24000, or 48000 for bandwidth extension (donglaotts[sr])")

    @app.post("/v1/audio/speech", dependencies=protected)
    async def openai_speech(req: SpeechRequest):
        """OpenAI-compatible: `voice` is the id of a built-in voice or a saved voice name; `speed` is applied after synthesis."""
        variant = req.model if req.model in variants else variants[0]
        return await run_in_threadpool(
            run_tts,
            variant,
            req.input,
            req.voice,
            None,
            req.response_format,
            speed=req.speed,
            seed=req.seed,
            sample_rate=req.sample_rate,
        )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app
