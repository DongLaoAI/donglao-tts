"""FlowLMModel: the causal transformer over codec latents + the LSD sampler head + the EOS head.

Sequence layout (see training/modules/conditioner.py and TrainableTTS.generate):
    [bos_before_voice, voice-prompt latents @ voice_proj, phoneme embeddings, bos latent, audio latents...]
Each audio position is the embedding of the previous latent; the backbone output z at a position conditions
the sampler head (next latent) and the EOS head (is the utterance over).
"""

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import Self

from donglaotts.modules.conditioners import ConditionProvider
from donglaotts.modules.mlp import SimpleMLPAdaLN
from donglaotts.modules.stateful_module import stamp_state_names
from donglaotts.modules.text_conditioner import LUTConditioner
from donglaotts.modules.transformer import StreamingTransformer
from donglaotts.utils.config import FlowLMConfig

logger = logging.getLogger(__name__)

FlowNet = Callable[..., torch.Tensor]


def lsd_decode(v_t: FlowNet, x_0: torch.Tensor, num_steps: int = 1) -> torch.Tensor:
    """Rebuild a latent from the noise x_0 (Lagrangian Self Distillation, https://arxiv.org/pdf/2505.18825).

    v_t(s, t, x) is the head conditioned on z; each step integrates the flow from time s to t."""
    current = x_0
    for i in range(num_steps):
        s = i / num_steps
        t = (i + 1) / num_steps
        flow_dir = v_t(s * torch.ones_like(x_0[..., :1]), t * torch.ones_like(x_0[..., :1]), current)
        current = current + flow_dir / num_steps
    return current


class FlowLMModel(nn.Module):
    """Transformer-based flow language model on a stream of codec latents.

    Args:
        conditioner: phoneme lookup table.
        flow_net: the per-frame sampler head.
        transformer: the causal backbone.
        dim: backbone width (d_model).
        ldim: latent dimension of the codec (64).
        z_dim: width of the backbone output read by the heads (None = dim).
        condition_provider: global conditions summed onto every audio-frame embedding (duration_delta).
    """

    emb_std: torch.Tensor  # latent normalisation buffers (set from the training latents)
    emb_mean: torch.Tensor

    def __init__(
        self,
        conditioner: LUTConditioner,
        flow_net: SimpleMLPAdaLN,
        transformer: StreamingTransformer,
        dim: int,
        ldim: int = 64,
        dtype: torch.dtype | None = None,
        insert_bos_before_voice: bool = True,
        z_dim: int | None = None,
        condition_provider: ConditionProvider | None = None,
    ):
        super().__init__()
        self.conditioner = conditioner
        self.ldim = ldim
        self.dim = dim
        self.dtype = dtype
        self.flow_net = flow_net
        self.register_buffer("emb_std", torch.ones(ldim, dtype=dtype))
        self.register_buffer("emb_mean", torch.zeros(ldim, dtype=dtype))
        self.bos_emb = nn.Parameter(torch.randn(ldim, dtype=dtype))
        self.insert_bos_before_voice = insert_bos_before_voice
        if insert_bos_before_voice:
            self.bos_before_voice = nn.Parameter(torch.randn((1, 1, dim), dtype=dtype))
        # projection of the voice-prompt latents into the backbone (zero until initialised / loaded)
        self.voice_proj_weight = nn.Parameter(torch.zeros((dim, ldim), dtype=torch.float32))
        self.input_linear = nn.Linear(ldim, dim, bias=False, dtype=dtype)
        self.condition_provider = condition_provider
        self.transformer = transformer
        self.out_norm = nn.LayerNorm(dim, eps=1e-5)
        self.z_proj = None if z_dim is None else nn.Linear(dim, z_dim, bias=False, dtype=dtype)
        self.out_eos = nn.Linear(z_dim or dim, 1, dtype=dtype)
        stamp_state_names(self)  # streaming-state lookup by absolute module name

    def audio_condition(self, batch: int = 1, duration_delta: float | torch.Tensor = 0.0) -> torch.Tensor | None:
        """[B, 1, dim] condition added to every audio-frame embedding (None without conditioners)."""
        if self.condition_provider is None:
            return None
        return self.condition_provider(batch, duration_delta)

    def voice_prefix(self, voice: torch.Tensor) -> torch.Tensor:
        """Backbone prefix [N, dim] of one voice prompt (after bos_before_voice, before the phonemes)."""
        weight = self.voice_proj_weight
        return F.linear(voice.to(weight.device, weight.dtype), weight)

    def text_prefix(self, text: torch.Tensor) -> torch.Tensor:
        """Backbone prefix [L, dim] of the embedded phonemes (v2 since 1.2.0 closes it with a separator)."""
        return text

    def head_net(self, voices: list[torch.Tensor]) -> FlowNet:
        """The sampler head for a batch with these voices (v2 binds the speaker embeddings here)."""
        return self.flow_net

    def embed_audio(self, sequence: torch.Tensor, **conditions) -> torch.Tensor:
        """input_linear of the (BOS-resolved) latents [B, S, ldim] plus the global conditions."""
        x = self.input_linear(sequence)
        cond = self.audio_condition(sequence.shape[0], **conditions)
        return x if cond is None else x + cond.to(x.dtype)

    @classmethod
    def from_pydantic_config(cls, config: FlowLMConfig, latent_dim: int) -> Self:
        d_model = config.transformer.d_model
        head_args = (latent_dim, config.flow.dim, latent_dim, config.z_dim or d_model, config.flow.depth)
        head_kwargs = {"num_time_conds": 2, "time_norm": config.time_norm}
        speaker = {}
        if config.flow.speaker_dim:  # DongLao-TTS v2: a speaker embedding conditions the head and the prefix
            from donglaottsv2.model import SpeakerMLPAdaLN

            flow_mlp = SpeakerMLPAdaLN(
                *head_args,
                speaker_dim=config.flow.speaker_dim,
                prev_dim=latent_dim if config.flow.prev_latent else 0,
                **head_kwargs,
            )
            speaker = {"speaker_dim": config.flow.speaker_dim}
        else:
            flow_mlp = SimpleMLPAdaLN(*head_args, **head_kwargs)
        conditioner = LUTConditioner(
            n_bins=config.lookup_table.n_bins,
            tokenizer_path=str(config.lookup_table.tokenizer_path),
            dim=d_model,
        )
        transformer = StreamingTransformer.from_pydantic_config(config.transformer)
        c = config.conditioners
        provider = ConditionProvider(d_model, c) if c.duration_delta else None
        return cls(
            flow_net=flow_mlp,
            transformer=transformer,
            dim=d_model,
            conditioner=conditioner,
            ldim=latent_dim,
            dtype=getattr(torch, config.dtype),
            insert_bos_before_voice=config.insert_bos_before_voice,
            z_dim=config.z_dim,
            condition_provider=provider,
            **speaker,
        )
