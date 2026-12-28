"""Engines of the web server that do not use PyTorch: ONNX (`onnx/student`) and GGUF (`gguf/student/student-<precision>.gguf`, C++ runtime).

Both look like `DongLaoTTS` to the server: `encode_voice(wav, sample_rate)`, `synthesize(text, latents, ...) -> Synthesis`.
A model id is one of: student, teacher (PyTorch), onnx, gguf-f16, gguf-q8_0, gguf-f32. Only what is on disk is offered."""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

import numpy as np
import torch

from donglaotts.inference import VARIANTS, Synthesis, pytorch_dir
from donglaotts.text import Phonemes, check_pauses, pause_after, split_chunks

PRECISIONS = ("f16", "q8_0", "f32")
MODEL_SUFFIXES = {
    "student": "student-PyTorch",
    "teacher": "teacher-PyTorch",
    "onnx": "student-ONNX",
    "gguf-f16": "student-GGUF16",
    "gguf-q8_0": "student-GGUF-Q8_0",
    "gguf-f32": "student-GGUF32",
}
ALL_MODELS = (*VARIANTS, "onnx", *(f"gguf-{p}" for p in PRECISIONS))
RECOMMENDED = "gguf-f16"  # best size/speed/quality balance; marked "recommended" in the web UI when it is available


def model_labels(release: Path, remote: str | None = None) -> dict[str, str]:
    """Read the release tag from weights/v2 or Owner/DongLao-TTS-v2, independent of the server version."""
    source = Path(remote).name if remote else release.name
    match = re.fullmatch(r"(?:DongLao-TTS-)?(v[0-9]+(?:[.][0-9]+)*)", source, re.I)
    version = match[1].lower() if match else "v1"
    return {key: f"DongLao-TTS-{version}-{suffix}" for key, suffix in MODEL_SUFFIXES.items()}


def onnx_dir(release: str | Path) -> Path | None:
    for p in (Path(release) / "onnx" / "student", Path(release)):
        if (p / "lm_step.onnx").exists():
            return p
    return None


def gguf_file(release: str | Path, precision: str) -> Path | None:
    for d in (Path(release) / "gguf" / "student", Path(release)):
        if (d / f"student-{precision}.gguf").exists():
            return d / f"student-{precision}.gguf"
    return None


def cpp_files() -> tuple[Path, Path] | None:
    """(dtts_py.py, libdtts_c.so) of the C++ runtime. Searched in order: env DONGLAOTTS_CPP, the `cpp/` folder of a source checkout
    (never the current folder or other parents: this code is imported and run), then `<DONGLAOTTS_HOME>/cpp` (default ~/.cache/donglaotts/cpp: where `scripts/install_server.sh` or a runtime archive puts it,
    so a plain `pip install` of the wheel can use GGUF too). Layout: `tools/dtts_py.py` + `build*/libdtts_c.so`."""
    home = Path(os.environ.get("DONGLAOTTS_HOME", "~/.cache/donglaotts")).expanduser()
    roots = [Path(os.environ["DONGLAOTTS_CPP"])] if os.environ.get("DONGLAOTTS_CPP") else []
    repo = Path(__file__).resolve().parents[3]  # <repo>/src/donglaotts/serve/backends.py
    if (repo / "pyproject.toml").is_file() and (repo / "src" / "donglaotts").is_dir():
        roots.append(repo / "cpp")
    roots.append(home / "cpp")
    for r in roots:
        py = r / "tools" / "dtts_py.py"
        if not py.exists():
            continue
        for lib in sorted(r.glob("build*/libdtts_c.so")):
            return py, lib
    return None


DEFAULT_REPO = "DongLao/DongLao-TTS-v1"


def resolve(weights: str | None) -> tuple[Path, str | None]:
    """`weights` is a local release folder (weights/v1) or a Hugging Face base repo (OWNER/DongLao-TTS-v1).
    -> (folder with the release layout, repo or None). A repo is fetched into `~/.cache/donglaotts/<repo>` (env DONGLAOTTS_HOME),
    one format at a time, the first time its model is used."""
    if not weights:
        weights = "weights/v1" if Path("weights/v1").is_dir() else DEFAULT_REPO
    if Path(weights).is_dir():
        return Path(weights), None
    home = Path(os.environ.get("DONGLAOTTS_HOME", "~/.cache/donglaotts")).expanduser()
    return home / weights.replace("/", "--"), weights


def resolve_all(weights: str | None) -> list[tuple[str, Path, str | None]]:
    """Releases served together: `weights` is one folder / repo or a comma list of them ("weights/v1,weights/v2").
    Without `weights`: the v1 default, plus weights/v2 when that folder exists. -> [(tag such as "v2", folder, repo or None)]."""
    items = [w.strip() for w in (weights or "").split(",") if w.strip()]
    if not items:
        items = [str(resolve(None)[1] or resolve(None)[0])] + (["weights/v2"] if Path("weights/v2").is_dir() else [])
    out: list[tuple[str, Path, str | None]] = []
    for item in items:
        release, remote = resolve(item)
        tag = model_labels(release, remote)["student"].split("-")[2]
        if any(tag == t for t, _, _ in out):
            raise ValueError(f"two releases are {tag!r} ({weights!r}): give one folder or repo per version")
        out.append((tag, release, remote))
    return out


def available(release: str | Path, remote: str | None = None) -> list[str]:
    """Model ids that can be served: those on disk, or (for a repo) all of them, best first."""
    if remote:
        out = [*VARIANTS, "onnx"]
        return out + ([f"gguf-{p}" for p in PRECISIONS] if cpp_files() else [])
    out = [v for v in VARIANTS if (pytorch_dir(release) / v / "config.yaml").exists()]
    if onnx_dir(release):
        out.append("onnx")
    if cpp_files():
        out += [f"gguf-{p}" for p in PRECISIONS if gguf_file(release, p)]
    return out


def needs_download(release: Path, remote: str | None, model_id: str) -> bool:
    """Use the same cache check for the UI and the on-demand loader."""
    if not remote:
        return False
    if model_id in VARIANTS:
        return not (pytorch_dir(release) / model_id / "config.yaml").exists()
    if model_id == "onnx":
        return onnx_dir(release) is None
    return gguf_file(release, model_id[5:]) is None


def fetch(release: Path, remote: str | None, model_id: str) -> None:
    """Download what `model_id` needs from its own repo (and nothing else) unless it is already there."""
    if not remote or not needs_download(release, remote, model_id):
        return
    from donglaotts.hub import download_release

    fmt = "pytorch" if model_id in VARIANTS else "onnx" if model_id == "onnx" else f"{model_id[5:]}-gguf"
    download_release(remote, release, [fmt], [model_id] if model_id in VARIANTS else None)


def _result(wav: np.ndarray, sr: int, chunks: int) -> Synthesis:
    wav = np.asarray(wav, np.float32)
    return Synthesis(audio=wav, sample_rate=sr, seconds=len(wav) / sr, eos_fired=True, chunks=chunks)


class OnnxEngine:
    kind = "onnx"
    device = torch.device("cpu")

    def __init__(self, release: str | Path):
        from donglaotts.onnx import OnnxTTS

        self.tts = OnnxTTS(str(onnx_dir(release)))
        self.sample_rate = self.tts.sample_rate
        self.speaker_voice = self.tts.speaker_voice
        self._lock = threading.Lock()

    def encode_voice(self, wav, sample_rate=None) -> np.ndarray:
        with self._lock:
            return self.tts.encode_voice(np.asarray(wav, np.float32), sample_rate)[0]

    def synthesize(
        self,
        text,
        latents,
        temperature=None,
        cfg=None,
        seed=None,
        eos_threshold=None,
        max_seconds=None,
        pauses=None,
        **_,
    ):
        voice = np.ascontiguousarray(np.asarray(latents, np.float32).reshape(1, -1, 64))
        with self._lock:
            wav = self.tts.synthesize_long(
                text,
                voice,
                temp=temperature,
                eos_threshold=eos_threshold,
                max_sec=max_seconds,
                seed=seed,
                pauses=pauses,
            )
        return _result(wav, self.sample_rate, 1)


class GgufEngine:
    """The C++ runtime through ctypes. It has no voice encoder: cloning from audio uses `encoder.onnx` of the ONNX folder if there is one
    (3 files, no PyTorch); built-in and saved voices need nothing."""

    kind = "gguf"
    device = torch.device("cpu")

    def __init__(self, release: str | Path, precision: str, remote: str | None = None):
        self.remote = remote
        files = cpp_files()
        if files is None:
            raise RuntimeError("the C++ runtime is not built (cpp/tools/build.sh native) or DONGLAOTTS_CPP is not set")
        sys.path.insert(0, str(files[0].parent))
        try:
            from dtts_py import CppTTS
        finally:
            sys.path.remove(str(files[0].parent))
        model = gguf_file(release, precision)
        vocab = next(
            (p for p in (model.parent / "phonemes.json", pytorch_dir(release) / "phonemes.json") if p.exists()),
            None,
        )
        self.tts = CppTTS(str(model), lib=str(files[1]), vocab=str(vocab) if vocab else None)
        self.sample_rate = self.tts.sample_rate
        self._enc_dir = onnx_dir(release)
        self.speaker_voice = getattr(self.tts, "speaker_dim", 0) > 0
        self.default_seed = 0
        self._enc = None
        self._lock = threading.Lock()

    def encode_voice(self, wav, sample_rate=None) -> np.ndarray:
        if self._enc is None:
            from donglaotts.onnx import VoiceEncoder

            if self._enc_dir is not None:
                self._enc = VoiceEncoder(self._enc_dir)
            elif self.remote:  # only the 3 encoder files of the ONNX repo
                self._enc = VoiceEncoder.from_pretrained(self.remote + "-onnx")
            else:
                raise ValueError(
                    "GGUF has no voice encoder: use a built-in voice, or download the ONNX files (donglaotts download --formats onnx)"
                )
        return self._enc.encode(np.asarray(wav, np.float32), sample_rate)

    def synthesize(
        self,
        text,
        latents,
        temperature=None,
        cfg=None,
        seed=None,
        eos_threshold=None,
        max_seconds=None,
        pauses=None,
        **_,
    ):
        pauses = check_pauses(pauses)
        kw = {}
        if temperature is not None:
            kw["temp"] = float(temperature)
        if eos_threshold is not None:
            kw["eos_threshold"] = float(eos_threshold)
        if max_seconds is not None:
            kw["max_sec"] = float(max_seconds)
        voice = np.ascontiguousarray(np.asarray(latents, np.float32).reshape(-1, 64))
        sentences = [(str(text), "paragraph")] if isinstance(text, Phonemes) else split_chunks(str(text))
        parts: list[np.ndarray] = []
        with self._lock:
            for i, (s, _b) in enumerate(sentences):
                if i:
                    parts.append(
                        np.zeros(
                            int(self.sample_rate * pause_after(sentences[i - 1][1], None, pauses) / 1000), np.float32
                        )
                    )
                run = self.tts.synthesize_phonemes if isinstance(text, Phonemes) else self.tts.synthesize
                wav, _ = run(s, voice, seed=(self.default_seed if seed is None else seed) + i, **kw)
                parts.append(wav)
        return _result(np.concatenate(parts) if parts else np.zeros(0, np.float32), self.sample_rate, len(sentences))


def load(release: str | Path, model_id: str, remote: str | None = None):
    if model_id == "onnx":
        return OnnxEngine(release)
    return GgufEngine(release, model_id.removeprefix("gguf-"), remote)
