"""DongLao-TTS v2 model = the v1 FlowLM plus a speaker embedding (CuteTTS ECAPA, 256-d), which enters in two places:

    backbone prefix   [bos_before_voice, speaker token, voice-prompt latents, phonemes, bos latent, audio...]
    flow head         AdaLN: one bias-free projection per residual block and one for the final layer

With `flow.prev_latent` (the released weights since 1.2.0):

    backbone prefix   [bos_before_voice, speaker, speaker_end, voice latents, voice_end, phonemes, text_end, bos latent, ...]
    flow head         the previous latent frame is projected to a token of its own; one self-attention layer over
                      [condition, previous frame, noisy frame] updates the noisy frame (zeros for the first frame)
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.modules.mlp import LayerNorm, SimpleMLPAdaLN, modulate
from donglaottsv2.voice import split_voice


class PrevTokenFusion(nn.Module):
    """The previous latent frame as its own token: self-attention over [condition, previous frame, noisy frame], of which
    only the noisy frame's output is kept. Plain matmul / softmax: the LSD objective takes forward-mode derivatives."""

    def __init__(self, width: int, prev_dim: int, num_heads: int = 8):
        super().__init__()
        assert width % num_heads == 0, (width, num_heads)
        self.num_heads = num_heads
        self.cond_proj = nn.Linear(prev_dim, width)
        self.norm = LayerNorm(width, eps=1e-6)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.kv_proj = nn.Linear(width, 2 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """x, y: [..., width] noisy-frame token and condition token; prev: [..., prev_dim]. Returns the new x."""
        cond = self.cond_proj(prev.to(x.dtype)).to(x.dtype)
        tokens = self.norm(torch.stack([y.to(x.dtype).expand_as(x), cond, x], dim=-2))  # [..., 3, width]
        head_dim = x.shape[-1] // self.num_heads

        def split(t: torch.Tensor) -> torch.Tensor:  # [..., n, width] -> [..., heads, n, head_dim]
            return t.reshape(*t.shape[:-1], self.num_heads, head_dim).transpose(-2, -3)

        q = split(self.q_proj(tokens[..., 2:, :]))
        k, v = (split(t) for t in self.kv_proj(tokens).chunk(2, dim=-1))
        att = torch.softmax((q @ k.transpose(-1, -2)).float() * head_dim**-0.5, dim=-1).to(v.dtype)
        out = (att @ v).transpose(-2, -3).flatten(-2)[..., 0, :]
        return x + self.out_proj(out).to(x.dtype)


class SpeakerMLPAdaLN(SimpleMLPAdaLN):
    """The v1 flow head with a speaker term added to every AdaLN modulation (zero = no speaker)."""

    def __init__(self, *args, speaker_dim: int, prev_dim: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.speaker_dim = speaker_dim
        self.prev_dim = prev_dim
        width = self.model_channels
        self.spk_mod = nn.ModuleList([nn.Linear(speaker_dim, 3 * width, bias=False) for _ in self.res_blocks])
        self.spk_final = nn.Linear(speaker_dim, 2 * width, bias=False)
        self.zero_speaker_layers()
        self.prev_fusion = PrevTokenFusion(width, prev_dim) if prev_dim else None

    def zero_speaker_layers(self) -> None:
        for layer in [*self.spk_mod, self.spk_final]:
            nn.init.zeros_(layer.weight)

    def forward(
        self, c: torch.Tensor, *args: torch.Tensor, spk: torch.Tensor | None = None, prev: torch.Tensor | None = None
    ) -> torch.Tensor:
        """c: backbone output; args: the two LSD times then the noise; spk: [N, speaker_dim], rows aligned with c;
        prev: [N, prev_dim] previous latent frame (None = first frame, zeros)."""
        if spk is None and self.prev_fusion is None:
            return super().forward(c, *args)
        ts, x = args[:-1], args[-1]
        assert len(ts) == self.num_time_conds, f"expected {self.num_time_conds} time conditions, got {len(ts)}"
        x = self.input_proj(x)
        y = self.cond_embed(c) + sum(emb(t) for emb, t in zip(self.time_embed, ts)) / self.num_time_conds
        if self.prev_fusion is not None:
            x = self.prev_fusion(x, y, x.new_zeros(*x.shape[:-1], self.prev_dim) if prev is None else prev)
        if spk is None:
            spk = x.new_zeros(*x.shape[:-1], self.speaker_dim)
        y_act = F.silu(y)
        for block, spk_layer in zip(self.res_blocks, self.spk_mod):
            mod = block.adaLN_modulation[1](y_act) + spk_layer(spk)
            shift, scale, gate = mod.chunk(3, dim=-1)
            x = x + gate * block.mlp(modulate(block.in_ln(x), shift, scale))
        final = self.final_layer
        shift, scale = (final.adaLN_modulation[1](y_act) + self.spk_final(spk)).chunk(2, dim=-1)
        return final.linear(modulate(final.norm_final(x), shift, scale))


class FlowLMModelV2(FlowLMModel):
    """`voice` arguments are v2 voices [4 + T, 64] (see `donglaottsv2.voice`)."""

    def __init__(self, *args, speaker_dim: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.speaker_dim = speaker_dim
        self.lm_speaker_proj = nn.Linear(speaker_dim, self.dim, bias=False)
        self.separators = bool(self.flow_net.prev_dim)
        if self.separators:  # learned tokens that close the speaker token, the voice prompt and the text
            self.spk_end_emb = nn.Parameter(torch.randn(self.dim))
            self.voice_end_emb = nn.Parameter(torch.randn(self.dim))
            self.text_end_emb = nn.Parameter(torch.randn(self.dim))

    def speaker_token(self, speaker: torch.Tensor) -> torch.Tensor:
        """[..., speaker_dim] -> [..., dim]: the prefix token."""
        return self.lm_speaker_proj(speaker.to(self.lm_speaker_proj.weight.dtype))

    def voice_prefix(self, voice: torch.Tensor) -> torch.Tensor:
        speaker, latents = split_voice(voice)
        prompt = super().voice_prefix(latents)
        token = self.speaker_token(speaker[None]).to(prompt.dtype)
        if not self.separators:
            return torch.cat([token, prompt], dim=0)
        return torch.cat([token, self.spk_end_emb[None].to(prompt), prompt, self.voice_end_emb[None].to(prompt)], dim=0)

    def text_prefix(self, text: torch.Tensor) -> torch.Tensor:
        return torch.cat([text, self.text_end_emb[None].to(text)], dim=0) if self.separators else text

    def head_net(self, voices: list[torch.Tensor]):
        speakers = torch.stack([split_voice(v)[0] for v in voices]).to(self.bos_emb.device, torch.float32)
        return partial(self.flow_net, spk=speakers)
