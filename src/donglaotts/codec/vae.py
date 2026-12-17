"""Self-contained CuteTTS audio VAE (encoder + decoder), adapted from OPPO CuteTTS (Apache-2.0), itself adapted from
Descript Audio Codec (MIT). Only what distillation needs: construct, load the released weights, encode, decode."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
HOP = 1920
LATENT_DIM = 64
TEACHER_DIM = 1536  # decoder width of the original CuteTTS VAE (the released decoder is the distilled 768-ch one)


class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, padding: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._p = padding

    def forward(self, x):
        return super().forward(F.pad(x, (self._p * 2, 0)))


class CausalTransposeConv1d(nn.ConvTranspose1d):
    def __init__(self, *args, padding: int = 0, output_padding: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._trim = padding * 2 - output_padding

    def forward(self, x):
        y = super().forward(x)
        return y if self._trim == 0 else y[..., : -self._trim]


def WNConv(*a, **k):
    return weight_norm(CausalConv1d(*a, **k))


def WNConvT(*a, **k):
    return weight_norm(CausalTransposeConv1d(*a, **k))


def _snake(x, alpha):
    """x + sin^2(a x)/a, evaluated in fp32 even under bf16 autocast (sin of a large phase is the precision hazard)."""
    xf = x.float()
    a = alpha.float()
    return (xf + (a + 1e-9).reciprocal() * torch.sin(a * xf).pow(2)).to(x.dtype)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return _snake(x, self.alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation=1, kernel=7, groups=1):
        super().__init__()
        pad = ((kernel - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            WNConv(dim, dim, kernel_size=kernel, dilation=dilation, padding=pad, groups=groups),
            Snake1d(dim),
            WNConv(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        return x + self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, stride, groups):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(cin),
            WNConvT(
                cin,
                cout,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
            ),
            ResidualUnit(cout, 1, groups=groups),
            ResidualUnit(cout, 3, groups=groups),
            ResidualUnit(cout, 9, groups=groups),
        )

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    """`model` = [dw7(64), 1x1(64->C), 4 x DecoderBlock(C/2^i -> C/2^(i+1)), Snake, conv7(->1), Tanh]."""

    def __init__(self, channels: int, rates=(16, 8, 5, 3), input_channel: int = LATENT_DIM):
        super().__init__()
        layers = [
            WNConv(input_channel, input_channel, kernel_size=7, padding=3, groups=input_channel),
            WNConv(input_channel, channels, kernel_size=1),
        ]
        for i, s in enumerate(rates):
            out = channels // 2 ** (i + 1)
            layers.append(DecoderBlock(channels // 2**i, out, s, groups=out))
        layers += [Snake1d(out), WNConv(out, 1, kernel_size=7, padding=3), nn.Tanh()]
        self.model = nn.Sequential(*layers)
        self.channels, self.rates = channels, tuple(rates)

    def forward(self, x):
        return self.model(x)

    def stage_widths(self):
        return [self.channels // 2**i for i in range(len(self.rates) + 1)]

    def forward_feats(self, x):
        """(waveform, [S0..S4]) where S_i is the activation entering block i (S4 = input of the final snake)."""
        feats = []
        m = self.model
        x = m[1](m[0](x))
        feats.append(x)
        for i in range(len(self.rates)):
            x = m[2 + i](x)
            feats.append(x)
        x = m[-1](m[-2](m[-3](x)))
        return x, feats


class EncoderBlock(nn.Module):
    def __init__(self, cout, stride, groups):
        super().__init__()
        cin = cout // 2
        self.block = nn.Sequential(
            ResidualUnit(cin, 1, groups=groups),
            ResidualUnit(cin, 3, groups=groups),
            ResidualUnit(cin, 9, groups=groups),
            Snake1d(cin),
            WNConv(cin, cout, kernel_size=2 * stride, stride=stride, padding=math.ceil(stride / 2)),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model=128, latent_dim=LATENT_DIM, strides=(3, 5, 8, 16)):
        super().__init__()
        blocks = [WNConv(1, d_model, kernel_size=7, padding=3)]
        for s in strides:
            d_model *= 2
            blocks.append(EncoderBlock(d_model, s, groups=d_model // 2))
        self.block = nn.Sequential(*blocks)
        self.fc_mu = WNConv(d_model, latent_dim, kernel_size=3, padding=1)
        self.fc_logvar = WNConv(
            d_model, latent_dim, kernel_size=3, padding=1
        )  # unused (posterior "sigma"), kept for keys

    def forward(self, x):
        return self.fc_mu(self.block(x))


class CuteVAE(nn.Module):
    def __init__(
        self, decoder_dim=TEACHER_DIM, encoder_rates=(3, 5, 8, 16), decoder_rates=(16, 8, 5, 3), encoder_dim=128
    ):
        super().__init__()
        self.encoder = Encoder(encoder_dim, LATENT_DIM, encoder_rates)
        self.decoder = Decoder(decoder_dim, decoder_rates)

    @torch.no_grad()
    def encode_mean(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B, 1, T] (24 kHz) -> posterior mean [B, 64, ceil(T/1920)]."""
        return self.encoder(F.pad(wav, (0, (-wav.shape[-1]) % HOP)))


def strip_weight_norm(module: nn.Module) -> nn.Module:
    for m in module.modules():
        try:
            remove_weight_norm(m)
        except ValueError:
            pass
    return module
