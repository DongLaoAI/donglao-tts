"""
Taken from
https://github.com/LTH14/mar/blob/fe470ac24afbee924668d8c5c83e9fec60af3a73/models/diffloss.py

"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


def _rms_norm(x: torch.Tensor, alpha: torch.Tensor, eps: float, mode: str = "var") -> torch.Tensor:
    """mode "var": x * alpha / sqrt(Var(x) + eps)  (Pocket TTS; unbiased variance, so the mean is
    removed in the denominator but not in the numerator).
    mode "rms": x * alpha / sqrt(E[x^2] + eps)     (standard RMSNorm; Phonon)."""
    assert x.dim() >= alpha.dim()
    x_dtype = x.dtype
    if mode == "var":
        scale = eps + x.var(dim=-1, keepdim=True)
    elif mode == "rms":
        scale = eps + x.float().square().mean(dim=-1, keepdim=True)
    else:
        raise ValueError(f"Unknown time_norm: {mode}")
    y = (x * (alpha.to(scale) * torch.rsqrt(scale))).to(x_dtype)
    return y


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, mode: str = "var"):
        super().__init__()
        self.eps = eps
        self.mode = mode
        alpha_shape = (dim,)
        self.alpha = nn.Parameter(torch.full(alpha_shape, 1.0, requires_grad=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.alpha, self.eps, self.mode)


class LayerNorm(nn.Module):
    """Reimplementation of LayerNorm because the default one doesn't support jvp."""

    def __init__(self, channels: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        if hasattr(self, "weight"):
            x = x * self.weight + self.bias
        return x


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    freqs: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        max_period: int = 10000,
        norm_mode: str = "var",
    ):
        super().__init__()
        blocks = [
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        ]
        blocks.append(RMSNorm(hidden_size, mode=norm_mode))
        self.mlp = nn.Sequential(*blocks)
        self.frequency_embedding_size = frequency_embedding_size
        half = frequency_embedding_size // 2
        self.register_buffer("freqs", torch.exp(-math.log(max_period) * torch.arange(start=0, end=half) / half))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t * self.freqs.to(t.dtype)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        assert not (self.frequency_embedding_size % 2)
        t_emb = self.mlp(embedding)
        return t_emb


class ResBlock(nn.Module):
    """
    A residual block that can optionally change the number of channels.
    :param channels: the number of input channels.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels

        self.in_ln = LayerNorm(channels, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels, bias=True),
            nn.SiLU(),
            nn.Linear(channels, channels, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(channels, 3 * channels, bias=True))

    def forward(self, x: torch.Tensor, y_act: torch.Tensor) -> torch.Tensor:
        # y_act = SiLU(conditioning), computed once per call by SimpleMLPAdaLN and shared by all
        # blocks (adaLN_modulation[0] is that SiLU; same function, one evaluation instead of seven).
        mod = self.adaLN_modulation[1](y_act)
        shift_mlp, scale_mlp, gate_mlp = mod.chunk(3, dim=-1)
        h = modulate(self.in_ln(x), shift_mlp, scale_mlp)
        h = self.mlp(h)
        return x + gate_mlp * h


class FinalLayer(nn.Module):
    """
    The final layer adopted from DiT.
    """

    def __init__(self, model_channels: int, out_channels: int):
        super().__init__()
        self.norm_final = LayerNorm(model_channels, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(model_channels, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 2 * model_channels, bias=True))

    def forward(self, x: torch.Tensor, c_act: torch.Tensor) -> torch.Tensor:
        mod = self.adaLN_modulation[1](c_act)
        shift, scale = mod.chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SimpleMLPAdaLN(nn.Module):
    """Taken from https://arxiv.org/abs/2406.11838: the AdaLN MLP that samples one latent frame.

    :param in_channels: channels in the input Tensor (the noise / latent).
    :param model_channels: base channel count of the model.
    :param out_channels: channels in the output Tensor.
    :param cond_channels: channels in the condition (the backbone output z).
    :param num_res_blocks: number of residual blocks.
    :param num_time_conds: time embeddings averaged into the condition (LSD uses two: start and target time).
    """

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        cond_channels: int,
        num_res_blocks: int,
        num_time_conds: int = 2,
        time_norm: str = "rms",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.num_time_conds = num_time_conds

        self.time_embed = nn.ModuleList(
            [TimestepEmbedder(model_channels, norm_mode=time_norm) for _ in range(num_time_conds)]
        )
        self.cond_embed = nn.Linear(cond_channels, model_channels)
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList([ResBlock(model_channels) for _ in range(num_res_blocks)])
        self.final_layer = FinalLayer(model_channels, out_channels)

    def forward(self, c: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        """
        :param c: conditioning from the AR transformer.
        :param args: `num_time_conds` time tensors (start and target time), then an [N x C] input.
        :return: an [N x C] Tensor of outputs.
        """
        ts, x = args[:-1], args[-1]
        assert len(ts) == self.num_time_conds, f"Expected {self.num_time_conds} time conditions, got {len(ts)}"
        x = self.input_proj(x)
        y = self.cond_embed(c) + sum(emb(t) for emb, t in zip(self.time_embed, ts)) / self.num_time_conds
        y_act = F.silu(y)  # shared by every adaLN modulation below
        for block in self.res_blocks:
            x = block(x, y_act)
        return self.final_layer(x, y_act)
