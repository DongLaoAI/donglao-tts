"""The speaker encoder of `donglaottsv2.speaker` in plain numpy, for runtimes without PyTorch or ONNX Runtime (donglaotts_rs).

Same weights (`speaker_encoder/model.safetensors`), same maths (FbankECAPA, Apache-2.0, from CuteTTS by OPPO and Fudan
University); about a second of CPU time per reference clip.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from donglaotts.resample import resample

SAMPLE_RATE = 16000
MAX_SPEAKER_SEC = 30.0
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 80


def _load(path: Path) -> dict[str, np.ndarray]:
    """A safetensors file of float32 (and integer counter) tensors."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__" or info["dtype"] != "F32":
            continue
        start, end = info["data_offsets"]
        out[name] = np.frombuffer(data[start:end], "<f4").reshape(info["shape"])
    return out


def _mel_bank() -> np.ndarray:
    freqs = np.linspace(0, SAMPLE_RATE // 2, N_FFT // 2 + 1, dtype=np.float32)
    top = 2595.0 * np.log10(1.0 + (SAMPLE_RATE // 2) / 700.0)
    points = 700.0 * (10.0 ** (np.linspace(0.0, top, N_MELS + 2, dtype=np.float32) / 2595.0) - 1.0)
    left, center, right = points[:-2, None], points[1:-1, None], points[2:, None]
    up = (freqs - left) / np.maximum(center - left, 1e-8)
    down = (right - freqs) / np.maximum(right - center, 1e-8)
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


class SpeakerEncoder:
    def __init__(self, model_dir: str | Path):
        """`model_dir`: the `speaker_encoder` folder of a v2 release."""
        self.w = _load(Path(model_dir) / "model.safetensors")

    # ---- layers, on [channels, frames] ------------------------------------------------------------------------------
    def _conv(self, x, name, dilation=1, padding=0):
        weight, bias = self.w[f"{name}.weight"], self.w[f"{name}.bias"]
        out_ch, in_ch, k = weight.shape
        if padding:
            x = np.pad(x, ((0, 0), (padding, padding)))
        frames = x.shape[1] - dilation * (k - 1)
        y = np.zeros((out_ch, frames), np.float32)
        for tap in range(k):
            y += weight[:, :, tap] @ x[:, tap * dilation : tap * dilation + frames]
        return y + bias[:, None]

    def _bn(self, x, name):
        w = self.w
        scale = w[f"{name}.weight"] / np.sqrt(w[f"{name}.running_var"] + 1e-5)
        shift = w[f"{name}.bias"] - w[f"{name}.running_mean"] * scale
        return x * scale[:, None] + shift[:, None] if x.ndim == 2 else x * scale + shift

    def _conv_relu_bn(self, x, name, **kw):
        return self._bn(np.maximum(self._conv(x, f"{name}.conv", **kw), 0), f"{name}.bn")

    def _block(self, x, name, dilation):
        h = self._conv_relu_bn(x, f"{name}.conv1")
        splits = np.split(h, 8)
        out = []
        chunk = 0
        for i in range(7):  # Res2Net: each group also reads the previous group's output
            chunk = splits[i] + chunk
            chunk = self._conv(chunk, f"{name}.res2.convs.{i}", dilation=dilation, padding=dilation)
            chunk = self._bn(np.maximum(chunk, 0), f"{name}.res2.bns.{i}")
            out.append(chunk)
        h = self._conv_relu_bn(np.concatenate(out + [splits[7]]), f"{name}.conv2")
        w = self.w
        s = np.maximum(w[f"{name}.se.linear1.weight"] @ h.mean(1) + w[f"{name}.se.linear1.bias"], 0)
        s = 1.0 / (1.0 + np.exp(-(w[f"{name}.se.linear2.weight"] @ s + w[f"{name}.se.linear2.bias"])))
        return h * s[:, None] + x

    # ---- the model --------------------------------------------------------------------------------------------------
    def _log_mel(self, wav: np.ndarray) -> np.ndarray:
        x = np.pad(wav, N_FFT // 2, mode="reflect")
        window = np.zeros(N_FFT, np.float32)
        window[(N_FFT - WIN) // 2 :][:WIN] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)
        frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
        power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        return np.log(np.maximum(_mel_bank() @ power.T.astype(np.float32), 1e-6))

    def embed(self, audio: str | Path | np.ndarray, sample_rate: int | None = None) -> np.ndarray:
        """A reference clip (the whole of it, up to 30 s) -> unit-length speaker embedding [256] float32."""
        if isinstance(audio, (str, Path)):
            import soundfile as sf

            wav, sample_rate = sf.read(str(audio), dtype="float32", always_2d=True)
            wav = wav.mean(1)
        else:
            wav = np.asarray(audio, np.float32)
            if wav.ndim == 2:
                wav = wav.mean(1)
        sample_rate = sample_rate or SAMPLE_RATE
        wav = resample(wav[: int(MAX_SPEAKER_SEC * sample_rate)], int(sample_rate), SAMPLE_RATE)
        if len(wav) <= N_FFT // 2:
            raise ValueError("reference audio is too short")
        x = self._log_mel(wav)
        x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)  # instance norm
        out1 = self._conv_relu_bn(x, "layer1", padding=2)
        out2 = self._block(out1, "layer2", 2)
        out3 = self._block(out2, "layer3", 3)
        out4 = self._block(out3, "layer4", 4)
        h = np.maximum(self._conv(np.concatenate([out2, out3, out4]), "conv"), 0)
        # attentive statistics pooling with global context
        mean = np.broadcast_to(h.mean(1, keepdims=True), h.shape)
        std = np.broadcast_to(np.sqrt(h.var(1, ddof=1, keepdims=True) + 1e-10), h.shape)
        a = np.tanh(self._conv(np.concatenate([h, mean, std]), "pooling.linear1"))
        a = self._conv(a, "pooling.linear2")
        a = np.exp(a - a.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        mu = (a * h).sum(1)
        sigma = np.sqrt(np.maximum((a * h**2).sum(1) - mu**2, 1e-9))
        emb = self._bn(np.concatenate([mu, sigma]), "bn")
        emb = self.w["linear.weight"] @ emb + self.w["linear.bias"]
        return (emb / max(float(np.linalg.norm(emb)), 1e-12)).astype(np.float32)
