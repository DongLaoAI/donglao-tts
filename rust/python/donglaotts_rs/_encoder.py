"""The voice encoder's weights: the released codec (safetensors) -> one GGUF file for the Rust runtime, with numpy alone."""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from donglaotts._hf import cache_home
from donglaotts.hub import snapshot_download

STRIDES = (3, 5, 8, 16)
WEIGHTS = "codec/model.safetensors"
ALIGN = 64


def encoder_file(repo: str) -> Path:
    """The encoder of a released model. The first call downloads the codec (374 MB) and keeps the 164 MB that are needed."""
    folder = cache_home() / "rust"
    path = folder / f"{repo.replace('/', '--')}-encoder-f16.gguf"
    if path.is_file():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    released = cache_home() / "hub" / repo.replace("/", "--") / "main" / WEIGHTS  # there if the PyTorch model is in use
    if released.is_file():
        convert(released, path)
        return path
    download = folder / f"{path.stem}-download"  # a fixed place: an interrupted download is continued
    convert(Path(snapshot_download(repo, allow_patterns=[WEIGHTS], local_dir=download)) / WEIGHTS, path)
    shutil.rmtree(download, ignore_errors=True)
    return path


def local_encoder_file(safetensors: Path) -> Path:
    """The encoder GGUF of a local release (converted once per codec file)."""
    folder = cache_home() / "rust"
    stamp = safetensors.stat()
    path = folder / f"local-{stamp.st_size}-{stamp.st_mtime_ns}-encoder-f16.gguf"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        convert(safetensors, path)
    return path


def speaker_encoder_dir(repo: str) -> Path:
    """The speaker encoder of a released v2 model (downloaded once)."""
    return Path(snapshot_download(repo, allow_patterns=["speaker_encoder/*"])) / "speaker_encoder"


def convert(safetensors: Path, out: Path, half: bool = True) -> None:
    """Writes the encoder of `codec/model.safetensors`; the matrices as f16, or everything as f32 with `half=False`."""
    with open(safetensors, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    data = np.memmap(safetensors, np.uint8, "r", offset=8 + n)

    def get(name: str) -> np.ndarray:
        info = header[f"encoder.{name}"]
        if info["dtype"] != "F32":
            raise ValueError(f"{safetensors}: encoder.{name} is {info['dtype']}, expected F32")
        start, end = info["data_offsets"]
        return data[start:end].view("<f4").reshape(info["shape"])

    tensors: dict[str, np.ndarray] = {}

    def conv(to: str, name: str) -> None:
        # [out, in, taps] -> [out, taps * in]: a matrix that is applied to `taps` rows of the signal
        weight = get(f"{name}.weight")
        tensors[f"{to}.weight"] = weight.transpose(0, 2, 1).reshape(len(weight), -1).astype("<f2" if half else "<f4")
        tensors[f"{to}.bias"] = get(f"{name}.bias")

    conv("enc.in", "block.0")
    first = tensors["enc.in.weight"]  # 7 taps, and one that is zero: the matrix kernels want a multiple of four
    tensors["enc.in.weight"] = np.concatenate([np.zeros_like(first[:, :1]), first], 1)
    for i in range(len(STRIDES)):
        for j in range(3):
            unit = f"block.{i + 1}.block.{j}.block"
            tensors[f"enc.{unit}.0.alpha"] = get(f"{unit}.0.alpha").reshape(-1)
            tensors[f"enc.{unit}.1.weight"] = get(f"{unit}.1.weight").reshape(-1, 7)
            tensors[f"enc.{unit}.1.bias"] = get(f"{unit}.1.bias")
            tensors[f"enc.{unit}.2.alpha"] = get(f"{unit}.2.alpha").reshape(-1)
            conv(f"enc.{unit}.3", f"{unit}.3")
        tensors[f"enc.block.{i + 1}.block.3.alpha"] = get(f"block.{i + 1}.block.3.alpha").reshape(-1)
        conv(f"enc.down{i}", f"block.{i + 1}.block.4")
    conv("enc.mu", "fc_mu")
    write_gguf(out, tensors)


def write_gguf(path: Path, tensors: dict[str, np.ndarray]) -> None:
    def string(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()

    meta = [
        string("general.architecture") + struct.pack("<I", 8) + string("donglaotts-encoder"),
        string("general.alignment") + struct.pack("<II", 4, ALIGN),
    ]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta)
    at = 0
    for name, t in tensors.items():
        kind = {"<f4": 0, "<f2": 1}[t.dtype.newbyteorder("<").str]
        head += string(name) + struct.pack(f"<I{t.ndim}QIQ", t.ndim, *reversed(t.shape), kind, at)
        at += -(-t.nbytes // ALIGN) * ALIGN
    # Written next to its place and then renamed, so that nobody reads half a file.
    fd, part = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(head + bytes(-len(head) % ALIGN))
            for t in tensors.values():
                f.write(np.ascontiguousarray(t).tobytes())
                f.write(bytes(-t.nbytes % ALIGN))
        os.replace(part, path)
    except BaseException:
        Path(part).unlink(missing_ok=True)
        raise
