"""Hugging Face layout of a release: one repository per format / precision, named `<base>-<suffix>`.

    OWNER/DongLao-TTS-v1               PyTorch student + teacher (safetensors fp32/bf16 + training checkpoint.pt), codec, phonemes   <- `from_pretrained` loads this
    OWNER/DongLao-TTS-v1-onnx          ONNX student (CPU, no PyTorch)
    OWNER/DongLao-TTS-v1-f32-gguf      GGUF student, f32
    OWNER/DongLao-TTS-v1-f16-gguf      GGUF student, f16 (recommended)
    OWNER/DongLao-TTS-v1-q8_0-gguf     GGUF student, q8_0 (smallest)

Locally (`weights/v1`) they live side by side: pytorch/, onnx/student/, gguf/student/ (see `download`).
"""

from pathlib import Path

from donglaotts import _hf
from donglaotts._hf import snapshot_download  # noqa: F401  (public: `from donglaotts.hub import snapshot_download`)

SUFFIX = {
    "pytorch": "",
    "checkpoints": "",  # same repository as pytorch: only the checkpoint.pt files
    "onnx": "-onnx",
    "f32-gguf": "-f32-gguf",
    "f16-gguf": "-f16-gguf",
    "q8_0-gguf": "-q8_0-gguf",
}
ALIASES = {"gguf": "f16-gguf"}


def repo_id(base: str, kind: str) -> str:
    """`repo_id("OWNER/DongLao-TTS-v1", "f16-gguf")` -> "OWNER/DongLao-TTS-v1-f16-gguf"."""
    kind = ALIASES.get(kind, kind)
    if kind not in SUFFIX:
        raise ValueError(f"unknown format {kind!r}; choose from {sorted(SUFFIX) + sorted(ALIASES)}")
    return base + SUFFIX[kind]


def download_release(
    base: str,
    out: str | Path = "weights/v1",
    formats: list[str] | None = None,
    variants: list[str] | None = None,
    revision: str | None = None,
) -> Path:
    """Fetch the chosen formats of `base` into the local layout under `out`; returns `out`."""
    out = Path(out)
    if not formats:
        raise ValueError(
            'choose the formats to download, e.g. ["onnx"]: each one is its own repo and nothing is fetched by default'
        )
    for kind in formats:
        kind = ALIASES.get(kind, kind)
        rid = repo_id(base, kind)
        if kind == "pytorch":
            patterns = ["codec/*", "speaker_encoder/*", "phonemes.json", "release.json", "README*.md"]
            patterns += [
                f"{v}/{f}"
                for v in (variants or ["student"])
                for f in ("model.safetensors", "model.bf16.safetensors", "config.yaml")
            ]
            target = out / "pytorch"
        elif kind == "checkpoints":
            patterns = [f"{v}/checkpoint.pt" for v in (variants or ["student"])]
            target = out / "pytorch"
        elif kind == "onnx":
            patterns, target = ["*"], out / "onnx" / "student"
        else:
            patterns, target = ["*"], out / "gguf" / "student"
        _hf.snapshot_download(repo_id=rid, revision=revision, allow_patterns=patterns, local_dir=str(target))
    return out
