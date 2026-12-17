"""FastAPI application: web UI at `/`, REST API at `/api/*`, OpenAI-style `/v1/audio/speech`.

donglaotts serve [--weights weights/v1 | OWNER/DongLao-TTS-v1] [--variants student,onnx,gguf-f16] [--port 8000]
(default: weights/v1 if it exists, else the Hugging Face repo DongLao/DongLao-TTS-v1; each model downloads on first use)
"""

import io
import json
import logging
import os
import re
import secrets
import threading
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

from donglaotts import __version__, audio_fx
from donglaotts import voices as presets_mod
from donglaotts.inference import VARIANTS, DongLaoTTS, pytorch_dir
from donglaotts.serve import backends
from donglaotts.text import Phonemes, phonemize

logger = logging.getLogger("donglaotts.serve")
STATIC = Path(__file__).parent / "static"
FORMATS = {"wav": ("audio/wav", "WAV", "PCM_16"), "flac": ("audio/flac", "FLAC", "PCM_16")}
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
    ):
        self.weights, self.device, self.remote = weights, device, remote
        self.variants = variants
        self.voices_dir = voices_dir
        voices_dir.mkdir(parents=True, exist_ok=True)
        self._models: dict = {}
        self._lock = threading.Lock()
        if preload:
            self.model(variants[0])  # the others load on first use (each one costs memory)

    def model(self, variant: str):
        if variant not in self.variants:
            raise HTTPException(400, f"model {variant!r} is not enabled (enabled: {self.variants})")
        with self._lock:
            if variant not in self._models:
                logger.info("loading %s ...", variant)
                try:
                    backends.fetch(
                        Path(self.weights), self.remote, variant
                    )  # a Hugging Face repo: download this format only
                    if variant in VARIANTS:
                        self._models[variant] = DongLaoTTS.from_pretrained(
                            self.weights, variant=variant, device=self.device
                        )
                    else:
                        self._models[variant] = backends.load(self.weights, variant, self.remote)
                except (RuntimeError, OSError, ImportError) as exc:
                    raise HTTPException(500, f"cannot load {variant}: {exc}") from exc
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

    def voice_path(self, name: str) -> Path:
        if not _NAME.fullmatch(name):
            raise HTTPException(400, "invalid voice name")
        p = self.voices_dir / f"{name}.wav"
        if not p.exists():
            raise HTTPException(404, f"voice {name!r} not found")
        return p


MAX_UPLOAD_SECONDS = 120  # a compressed file can decode to hours of audio: refuse before decoding


def _decode_upload(data: bytes) -> tuple[np.ndarray, int]:
    try:
        meta = sf.info(io.BytesIO(data))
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
) -> FastAPI:
    release, remote = backends.resolve(weights)
    weights = str(release)
    present = backends.available(release, remote)
    variants = variants or present or ["student"]  # default: every format found in `weights`
    for v in variants:
        if v not in backends.ALL_MODELS:
            raise ValueError(f"unknown model {v!r} (one of {list(backends.ALL_MODELS)})")
        if v not in present:
            raise ValueError(
                f"model {v!r} is not in {weights!r} (found: {present}); download it with donglaotts download"
            )
    api_key = api_key or os.environ.get("DONGLAOTTS_API_KEY") or None
    engine = Engine(weights, variants, device, Path(voices_dir), preload, remote)
    app = FastAPI(title="DongLao-TTS", version=__version__, docs_url="/docs", redoc_url=None)
    app.state.engine = engine

    def auth(request: Request):
        if api_key is None:
            return
        got = request.headers.get("authorization", "")
        if not secrets.compare_digest(got, f"Bearer {api_key}"):
            raise HTTPException(401, "missing or wrong API key (Authorization: Bearer <key>)")

    protected = [Depends(auth)]

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        """A web page of another site must not be able to drive a local server (CSRF / DNS rebinding): requests that
        carry an Origin different from the Host they were sent to are refused. API clients (curl, SDKs) send no Origin."""
        origin = request.headers.get("origin")
        if origin and origin != "null" and urlsplit(origin).netloc != request.headers.get("host", ""):
            return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
        if origin == "null":
            return JSONResponse({"error": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    def voice_latents(model: DongLaoTTS, voice: str | None, data: bytes | None):
        if data is not None:
            wav, sr = _decode_upload(data)
            return model.encode_voice(wav, sample_rate=sr)
        if voice and voice.startswith("preset:"):
            try:
                preset = presets_mod.load_preset(voice[7:])
                return torch.from_numpy(preset) if isinstance(model, DongLaoTTS) else preset
            except KeyError as exc:
                raise HTTPException(404, str(exc)) from exc
        if voice:
            wav, sr = sf.read(str(engine.voice_path(voice)), dtype="float32", always_2d=True)
            return model.encode_voice(wav.mean(1), sample_rate=sr)
        raise HTTPException(400, "give a reference voice: a saved voice name or an uploaded audio file")

    def run_tts(variant, text, voice, data, fmt, phonemes=False, lang="auto", speed=1.0, pitch=0.0, volume=1.0, **kw):
        text = (text or "").strip()
        if not text:
            raise HTTPException(400, "text is empty")
        if len(text) > max_chars:
            raise HTTPException(413, f"text is {len(text)} characters, the limit is {max_chars}")
        if fmt not in FORMATS:
            raise HTTPException(400, f"format must be one of {list(FORMATS)}")
        if lang not in ("auto", "vi", "en"):
            raise HTTPException(400, "lang must be auto, vi or en")
        model = engine.model(variant)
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
        buf = io.BytesIO()
        mime, container, subtype = FORMATS[fmt]
        sf.write(buf, audio, result.sample_rate, format=container, subtype=subtype)
        headers = {
            "X-Audio-Seconds": f"{audio.size / result.sample_rate:.2f}",
            "X-EOS-Fired": str(result.eos_fired).lower(),
            "X-Chunks": str(result.chunks),
        }
        return Response(buf.getvalue(), media_type=mime, headers=headers)

    # ------------------------------------------------------------------ pages and info
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")  # css, js, logo (no secrets here)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/info", dependencies=protected)
    def info():
        from donglaotts.utils.config import load_config

        cfgs = {}
        for v in backends.available(weights, remote):
            try:
                c = load_config(
                    pytorch_dir(weights) / ("teacher" if v == "teacher" else "student") / "config.yaml",
                    assets_dir=pytorch_dir(weights),
                )
                temp, cfg_, eos = c.default_temperature, c.default_cfg_coef, c.default_eos_threshold
            except FileNotFoundError:  # no PyTorch part on disk: the documented defaults
                temp, cfg_, eos = 0.7, 1.0, -4.0
            cfgs[v] = {
                "enabled": v in variants,
                "loaded": v in engine._models,
                "label": backends.LABELS[v],
                "temperature": temp,
                "cfg": cfg_ if v in VARIANTS else None,
                "eos_threshold": eos,
            }
        return {
            "version": __version__,
            "sample_rate": 24000,
            "max_chars": max_chars,
            "auth": api_key is not None,
            "models": cfgs,
            "default_variant": variants[0],
        }

    @app.get("/api/system", dependencies=protected)
    def system():
        """Where the model runs and how loaded the machine is (for the web UI status panel)."""
        out: dict = {"device": "cpu", "loaded": sorted(engine._models), "cpu_load_pct": None, "ram": None, "gpu": None}
        loaded = next(iter(engine._models.values()), None)
        dev = (
            loaded.device
            if loaded is not None
            else torch.device(engine.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        )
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
        if dev.type == "cuda":
            free, total = torch.cuda.mem_get_info(dev)
            out["gpu"] = {
                "name": torch.cuda.get_device_name(dev),
                "total": total,
                "used": total - free,
                "process": torch.cuda.memory_reserved(dev),
            }
        return out

    # ------------------------------------------------------------------ voices
    @app.get("/api/voices", dependencies=protected)
    def list_voices():
        return {"voices": engine.voice_names()}

    @app.get("/api/presets", dependencies=protected)
    def list_presets():
        """Built-in named voices (gender, age, pitch, region). Use one as `voice=preset:<id>` in /api/tts."""
        return {"presets": presets_mod.presets(engine.preset_regions()), "regions": presets_mod.REGION_VI}

    @app.get("/api/presets/{voice_id}/audio", dependencies=protected)
    def preset_audio(voice_id: str):
        try:
            return FileResponse(presets_mod.preset_audio_path(voice_id), media_type="audio/flac")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/presets/{voice_id}/region", dependencies=protected)
    def set_preset_region(voice_id: str, region: str = Form("")):
        """Label a preset as Northern (`bac`), Southern (`nam`) or not labelled (empty); stored in the voices folder."""
        if region not in presets_mod.REGIONS:
            raise HTTPException(400, f"region must be one of {list(presets_mod.REGIONS)}")
        if voice_id not in presets_mod.preset_ids():
            raise HTTPException(404, f"unknown preset voice {voice_id!r}")
        engine.set_preset_region(voice_id, region)
        return {"id": voice_id, "region": region}

    @app.post("/api/voices", dependencies=protected)
    async def add_voice(name: str = Form(...), file: UploadFile = File(...)):
        name = name.strip()
        if not _NAME.match(name):
            raise HTTPException(400, "voice name: 1-64 letters, digits, space, - _ .")
        data = await file.read(int(max_upload_mb * 2**20) + 1)  # never buffer more than the limit
        if len(data) > max_upload_mb * 2**20:
            raise HTTPException(413, f"upload larger than {max_upload_mb} MB")
        wav, sr = _decode_upload(data)
        wav = wav[: int(sr * 12)]  # a prompt uses 5 s; keep a little more for listening
        sf.write(str(engine.voices_dir / f"{name}.wav"), wav, sr, subtype="PCM_16")
        return {"name": name, "seconds": round(len(wav) / sr, 2)}

    @app.delete("/api/voices/{name}", dependencies=protected)
    def delete_voice(name: str):
        engine.voice_path(name).unlink()
        return {"deleted": name}

    @app.get("/api/voices/{name}/audio", dependencies=protected)
    def voice_audio(name: str):
        return FileResponse(engine.voice_path(name), media_type="audio/wav")

    # ------------------------------------------------------------------ synthesis
    @app.post("/api/tts", dependencies=protected)
    async def tts(
        text: str = Form(...),
        voice: str | None = Form(None, description="name of a saved voice, or preset:<id> (see /api/presets)"),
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
            temperature=temperature,
            cfg=cfg,
            seed=seed,
            eos_threshold=eos_threshold,
            max_seconds=max_seconds,
        )

    @app.post("/api/phonemize", dependencies=protected)
    async def phonemize_text(text: str = Form(...), lang: str = Form("auto")):
        """The phonemes the model reads for `text`: correct them, then send them to /api/tts with phonemes=true."""
        if lang not in ("auto", "vi", "en"):
            raise HTTPException(400, "lang must be auto, vi or en")
        return {"phonemes": str(await run_in_threadpool(phonemize, text.strip(), lang))}

    class SpeechRequest(BaseModel):
        model: str = Field("student", description="a model id of /api/info: student, teacher, onnx, gguf-f16, ...")
        input: str
        voice: str = Field(description="name of a saved voice, or preset:<id> for a built-in voice")
        response_format: str = "wav"
        speed: float = Field(1.0, ge=0.5, le=2.0)
        seed: int | None = None

    @app.post("/v1/audio/speech", dependencies=protected)
    async def openai_speech(req: SpeechRequest):
        """OpenAI-compatible: `voice` is a saved voice name or preset:<id>; `speed` is applied after synthesis."""
        variant = req.model if req.model in variants else variants[0]
        return await run_in_threadpool(
            run_tts, variant, req.input, req.voice, None, req.response_format, speed=req.speed, seed=req.seed
        )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    return app
