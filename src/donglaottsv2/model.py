"""DongLao-TTS v2 model = the v1 FlowLM plus a speaker embedding (CuteTTS ECAPA, 256-d), which enters in two places:

    backbone prefix   [bos_before_voice, speaker token, voice-prompt latents, phonemes, bos latent, audio...]
    flow head         AdaLN: one bias-free projection per residual block and one for the final layer
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.modules.mlp import SimpleMLPAdaLN, modulate
from donglaottsv2.voice import split_voice


class SpeakerMLPAdaLN(SimpleMLPAdaLN):
    """The v1 flow head with a speaker term added to every AdaLN modulation (zero = no speaker)."""

    def __init__(self, *args, speaker_dim: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.speaker_dim = speaker_dim
        width = self.model_channels
        self.spk_mod = nn.ModuleList([nn.Linear(speaker_dim, 3 * width, bias=False) for _ in self.res_blocks])
        self.spk_final = nn.Linear(speaker_dim, 2 * width, bias=False)
        self.zero_speaker_layers()

    def zero_speaker_layers(self) -> None:
        for layer in [*self.spk_mod, self.spk_final]:
            nn.init.zeros_(layer.weight)

    def forward(self, c: torch.Tensor, *args: torch.Tensor, spk: torch.Tensor | None = None) -> torch.Tensor:
        """c: backbone output; args: the two LSD times then the noise; spk: [N, speaker_dim], rows aligned with c."""
        if spk is None:
            return super().forward(c, *args)
        ts, x = args[:-1], args[-1]
        assert len(ts) == self.num_time_conds, f"expected {self.num_time_conds} time conditions, got {len(ts)}"
        x = self.input_proj(x)
        y = self.cond_embed(c) + sum(emb(t) for emb, t in zip(self.time_embed, ts)) / self.num_time_conds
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

    def speaker_token(self, speaker: torch.Tensor) -> torch.Tensor:
        """[..., speaker_dim] -> [..., dim]: the prefix token."""
        return self.lm_speaker_proj(speaker.to(self.lm_speaker_proj.weight.dtype))

    def voice_prefix(self, voice: torch.Tensor) -> torch.Tensor:
        speaker, latents = split_voice(voice)
        prompt = super().voice_prefix(latents)
        return torch.cat([self.speaker_token(speaker[None]).to(prompt.dtype), prompt], dim=0)

    def head_net(self, voices: list[torch.Tensor]):
        speakers = torch.stack([split_voice(v)[0] for v in voices]).to(self.bos_emb.device, torch.float32)
        return partial(self.flow_net, spk=speakers)
