"""DongLaoCodec: the CuteTTS audio VAE with the distilled student decoder, as one self-contained module.

    encoder  = the ORIGINAL CuteTTS encoder (frozen, 82.1M params)           audio 24 kHz -> latents [B, 64, frames] @ 12.5 Hz
    decoder  = your distilled student (768 channels, 11.5M params)           latents -> audio 24 kHz

The latents are the CuteTTS VAE posterior mean, so an LM/DiT trained on CuteTTS latents plugs in unchanged
(CuteTTS' `vae.encode(x).mode()` is the same tensor, transposed to [B, T, 64]).

    from donglaotts.codec import DongLaoCodec
    codec = DongLaoCodec.from_pretrained("weights/v1/pytorch/codec", device="cuda")
    z = codec.encode("a.wav")                                      # [1, 64, F]   (path, tensor or numpy; any sample rate)
    wav = codec.decode(z)                                          # [1, 1, F * 1920] at 24 kHz
    wav = codec.reconstruct("a.wav")                               # encode -> decode, trimmed to the input length
    codec.save_wav("out.wav", wav)

Weights (`model.safetensors`, weight-norm folded, fp32) + `config.json` live in one directory; no HF cache needed.
Encoder weights are the unmodified CuteTTS release (Apache-2.0, OPPO & Fudan University; DAC-derived layers MIT).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from donglaotts.resample import resample

from .vae import FRAME_RATE, HOP, LATENT_DIM, SAMPLE_RATE, Decoder, Encoder, strip_weight_norm

FRAME_SIZE = HOP  # 24 kHz / 12.5 Hz = 1920 samples per latent frame


class DongLaoCodec(nn.Module):
    sample_rate = SAMPLE_RATE
    frame_rate = FRAME_RATE
    hop_length = HOP
    latent_dim = LATENT_DIM

    def __init__(
        self, decoder_dim: int = 768, encoder_dim: int = 128, encoder_rates=(3, 5, 8, 16), decoder_rates=(16, 8, 5, 3)
    ):
        super().__init__()
        self.config = dict(
            decoder_dim=decoder_dim,
            encoder_dim=encoder_dim,
            encoder_rates=list(encoder_rates),
            decoder_rates=list(decoder_rates),
            sample_rate=SAMPLE_RATE,
            frame_rate=FRAME_RATE,
            latent_dim=LATENT_DIM,
        )
        self.encoder = strip_weight_norm(Encoder(encoder_dim, LATENT_DIM, encoder_rates))
        self.decoder = strip_weight_norm(Decoder(decoder_dim, decoder_rates))
        self.eval().requires_grad_(False)

    # ------------------------------------------------------------------ io
    @classmethod
    def from_pretrained(cls, path: str | Path, device="cpu", dtype=torch.float32) -> DongLaoCodec:
        path = Path(path)
        cfg = json.load(open(path / "config.json"))
        m = cls(cfg["decoder_dim"], cfg["encoder_dim"], cfg["encoder_rates"], cfg["decoder_rates"])
        m.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
        m.info = cfg.get("info", {})
        return m.to(device=device, dtype=dtype).eval()

    def save_pretrained(self, path: str | Path, info: dict | None = None):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(path / "model.safetensors")
        )
        json.dump(dict(self.config, info=info or {}), open(path / "config.json", "w"), indent=2)

    @property
    def device(self):
        return next(self.parameters()).device

    # ------------------------------------------------------------------ audio helpers
    def _to_wave(self, audio, sample_rate=None) -> torch.Tensor:
        """path | numpy | tensor ([T], [C,T] or [B,1,T]) at `sample_rate` -> float tensor [B, 1, T'] at 24 kHz."""
        if isinstance(audio, (str, Path)):
            w, sr = sf.read(str(audio), dtype="float32", always_2d=True)  # [T, C]
            audio, sample_rate = torch.from_numpy(w.T), sr
        elif isinstance(audio, np.ndarray):
            audio = torch.from_numpy(audio)
        x = audio.float()
        if x.ndim == 1:
            x = x[None, None]
        elif x.ndim == 2:  # [C, T] -> mono
            x = x.mean(0, keepdim=True)[None]
        elif x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(f"expected [T], [C,T] or [B,1,T], got {tuple(audio.shape)}")
        sr = sample_rate or SAMPLE_RATE
        if sr != SAMPLE_RATE:
            x = torch.from_numpy(np.stack([resample(r, sr, SAMPLE_RATE) for r in x[:, 0].float().cpu().numpy()]))[
                :, None
            ].to(x.device)
        return x.to(self.device, self.encoder.fc_mu.weight.dtype)

    # ------------------------------------------------------------------ codec
    @torch.no_grad()
    def encode(self, audio, sample_rate: int | None = None) -> torch.Tensor:
        """-> latents [B, 64, ceil(T / 1920)] (posterior mean, 12.5 frames/s). Sample rate: pass for tensors/arrays, files carry their own."""
        x = self._to_wave(audio, sample_rate)
        return self.encoder(nn.functional.pad(x, (0, (-x.shape[-1]) % HOP)))

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """latents [B, 64, F] (or [B, F, 64]) -> waveform [B, 1, F * 1920] in [-1, 1]; `length` trims to that many samples."""
        z = latents.to(self.device, self.decoder.model[1].weight.dtype)
        if z.shape[1] != LATENT_DIM and z.shape[-1] == LATENT_DIM:
            z = z.transpose(1, 2)
        y = self.decoder(z)
        return y if length is None else y[..., :length]

    @torch.no_grad()
    def reconstruct(self, audio, sample_rate: int | None = None) -> torch.Tensor:
        """encode -> decode, output trimmed to the (24 kHz) input length: [B, 1, T']."""
        x = self._to_wave(audio, sample_rate)
        return self.decode(self.encode(x, SAMPLE_RATE), length=x.shape[-1])

    forward = reconstruct

    # ------------------------------------------------------------------ the slice the language model / trainer uses
    frame_size = FRAME_SIZE

    @torch.no_grad()
    def encode_to_latent(self, audio: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] 24 kHz -> [B, ceil(T / 1920), 64] (the LM's layout: frames first)."""
        pad = (-audio.shape[-1]) % FRAME_SIZE
        x = torch.nn.functional.pad(audio, (0, pad)) if pad else audio
        return self.encoder(x.to(self.encoder.fc_mu.weight.dtype)).transpose(1, 2)

    @torch.no_grad()
    def decode_from_latent(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, F, 64] -> [B, 1, F * 1920]. (`decode` guesses the layout; with F == 64 it would guess wrong.)"""
        return self.decoder(latents.to(self.decoder.model[1].weight.dtype).transpose(1, 2))

    def encoder_hash(self) -> str:
        """Digest of the encoder weights: identifies which encoder produced a packed dataset."""
        h = hashlib.sha256()
        for k, v in sorted(self.encoder.state_dict().items()):
            h.update(f"{k}:{tuple(v.shape)}".encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    @staticmethod
    def save_wav(path: str | Path, wav: torch.Tensor):
        sf.write(str(path), wav.squeeze().float().clamp(-1, 1).cpu().numpy(), SAMPLE_RATE)
