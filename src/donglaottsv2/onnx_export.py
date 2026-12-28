"""The parts of the ONNX export that DongLao-TTS v2 changes; `donglaotts export-onnx` picks them for a v2 release.

    prefix.onnx    same inputs as v1: `voice` is a v2 voice [1, 4 + Tv, 64] and the graph splits it
    lm_step*.onnx, lm_batch.onnx    one more input, `spk` [B, 256]
    speaker.onnx   (16 kHz wave [1, N]) -> speaker embedding [1, 256]

With `flow.prev_latent` the prefix has separator tokens and the flow head reads the previous frame. That frame is the graphs'
`latent` input (zeros while the KV cache is empty, when `latent` is the bos latent), so no further inputs are needed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from donglaotts.inference import pytorch_dir
from donglaotts.onnx import export as v1
from donglaottsv2.speaker import load_speaker_encoder
from donglaottsv2.voice import SPEAKER_DIM, SPEAKER_ROWS


def speaker_of(voice: torch.Tensor) -> torch.Tensor:
    """[1, 4 + T, 64] -> [1, 256]."""
    return voice[:, :SPEAKER_ROWS].reshape(1, SPEAKER_DIM)


def example_voice(latents: torch.Tensor) -> torch.Tensor:
    spk = F.normalize(torch.randn(1, SPEAKER_DIM), dim=-1)
    return torch.cat([spk.reshape(1, SPEAKER_ROWS, -1), latents], dim=1)


class PrefixEmbed(nn.Module):
    def __init__(self, fl):
        super().__init__()
        self.fl = fl

    def forward(self, tokens: torch.Tensor, voice: torch.Tensor) -> torch.Tensor:
        fl = self.fl
        token = fl.lm_speaker_proj(speaker_of(voice))[:, None, :]
        prompt = F.linear(voice[:, SPEAKER_ROWS:], fl.voice_proj_weight)
        text = fl.conditioner(tokens)
        if not fl.separators:
            return torch.cat([fl.bos_before_voice, token, prompt, text], dim=1)
        spk_end, voice_end, text_end = (e.view(1, 1, -1) for e in (fl.spk_end_emb, fl.voice_end_emb, fl.text_end_emb))
        return torch.cat([fl.bos_before_voice, token, spk_end, prompt, voice_end, text, text_end], dim=1)


def _head(self, z: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    head, spk = self.fl.flow_net, self._spk
    y = head.cond_embed(z) + self.tcond
    y_act = F.silu(y)
    h = head.input_proj(noise)
    if head.prev_fusion is not None:
        h = head.prev_fusion(h, y, self._prev)
    for block, layer in zip(head.res_blocks, head.spk_mod):
        shift, scale, gate = (block.adaLN_modulation[1](y_act) + layer(spk)).chunk(3, dim=-1)
        h = h + gate * block.mlp(block.in_ln(h) * (1 + scale) + shift)
    final = head.final_layer
    shift, scale = (final.adaLN_modulation[1](y_act) + head.spk_final(spk)).chunk(2, dim=-1)
    return noise + final.linear(final.norm_final(h) * (1 + scale) + shift)


def _after_first_frame(past_k: torch.Tensor) -> torch.Tensor:
    """[B, 1]: 1 when the KV cache holds positions, 0 during the prefill (traced, so it works on an empty cache)."""
    return torch.ones_like(past_k[:, 0, :, 0]).sum(dim=1, keepdim=True).clamp(max=1.0)


class LMStep(v1.LMStep):
    head = _head

    def forward(self, prefix, latent, noise, spk, *past):
        self._spk, self._prev = spk, latent * _after_first_frame(past[0])
        return super().forward(prefix, latent, noise, *past)


class LMStepFast(v1.LMStepFast):
    head = _head

    def forward(self, latent, noise, spk, cos, sin, *past):
        self._spk, self._prev = spk, latent  # never the first frame
        return super().forward(latent, noise, cos, sin, *past)


class LMStepBatch(v1.LMStepBatch):
    head = _head

    def forward(self, prefix, latent, noise, spk, cos, sin, bias, *past):
        self._spk, self._prev = spk, latent * _after_first_frame(past[0])
        return super().forward(prefix, latent, noise, cos, sin, bias, *past)


class SpeakerEncoder(nn.Module):
    """The speaker encoder with its STFT written as a convolution (torch.stft with a complex output does not export)."""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        fe = enc.feature_extract
        self.n_fft, self.hop = fe.n_fft, fe.hop_length
        left = (fe.n_fft - fe.win_length) // 2  # torch.stft centres a short window inside n_fft
        window = F.pad(fe.window.double(), (left, fe.n_fft - fe.win_length - left))
        bins = torch.arange(fe.n_fft // 2 + 1, dtype=torch.float64)[:, None]
        ang = 2 * math.pi * bins * torch.arange(fe.n_fft)[None] / fe.n_fft
        self.register_buffer("kernel", torch.cat([ang.cos() * window, -ang.sin() * window]).float()[:, None, :])
        self.register_buffer("mel", fe.mel_filter.float())

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        e = self.enc
        x = F.pad(wav[:, None, :], (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        re, im = F.conv1d(x, self.kernel, stride=self.hop).chunk(2, dim=1)
        x = torch.log(torch.matmul(self.mel, re * re + im * im).clamp_min(e.feature_extract.eps))
        o1 = e.layer1(e.instance_norm(x))
        o2 = e.layer2(o1)
        o3 = e.layer3(o2)
        o4 = e.layer4(o3)
        out = e.pooling(F.relu(e.conv(torch.cat([o2, o3, o4], dim=1))))
        return F.normalize(e.linear(e.bn(out)), dim=-1)


def export_speaker(weights: Path, out: Path, external: bool, tol: float) -> dict:
    """speaker.onnx, checked against the PyTorch encoder at two lengths; returns the config.json entries."""
    import onnxruntime as ort

    enc = load_speaker_encoder(pytorch_dir(weights) / "speaker_encoder")
    path = out / "speaker.onnx"
    v1._export(
        SpeakerEncoder(enc).eval(),
        (torch.randn(1, 16000 * 3) * 0.05,),
        path,
        ["wave16k"],
        ["spk"],
        {"wave16k": {1: "n"}},
    )
    if external:
        v1.externalize([path], out / "speaker.weights")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for n in (16000, 16000 * 7 + 123):
        wav = torch.randn(1, n) * 0.05
        with torch.no_grad():
            ref = enc(wav)["embedding"].numpy()
        worst = max(worst, float(np.abs(sess.run(None, {"wave16k": wav.numpy()})[0] - ref).max()))
    print(f"  parity speaker                max|err| = {worst:.2e}")
    assert worst < tol, f"speaker parity failed: {worst}"
    return {"speaker_dim": SPEAKER_DIM, "speaker_sample_rate": enc.sample_rate}
