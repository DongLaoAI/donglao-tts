"""Phonon's global duration_delta condition (gradium/phonon-31m-en); v3 drops num_speakers.

Both are turned into one [B, 1, d_model] vector that is ADDED to the embedding of every audio frame
(the output of `input_linear`), not to the voice or text prefix: in Gradium's Rust runtime
`backbone()` does `input.broadcast_add(conditions)` before the text embeddings are concatenated.

    e_t = W_audio z_{t-1} + c_duration

    c_duration = W_d [cos(phi), sin(phi)],  phi_i = scale * delta / max_period^(i / (half - 1))
                                      W_d: Linear(128, d_model, no bias)

Parameter names match the Phonon checkpoint (`condition_provider.conditioners.<name>.*`).
The projections start at zero, so a model with them is exactly the model without them at step 0.
"""

import torch
from torch import nn

from donglaotts.utils.config import ConditionersConfig

DEFAULT_DURATION_DELTA = 0.0


class DurationDeltaConditioner(nn.Module):
    def __init__(self, d_model: int, dim: int, scale: float, max_period: float):
        super().__init__()
        assert dim % 2 == 0 and dim >= 4, dim
        self.dim, self.scale, self.max_period = dim, scale, max_period
        self.output_proj = nn.Linear(dim, d_model, bias=False)
        nn.init.zeros_(self.output_proj.weight)

    def embedding(self, delta: torch.Tensor) -> torch.Tensor:  # [B] -> [B, dim], before the projection
        half = self.dim // 2
        # exponent i / (half - 1), as Gradium's sin_embedding: the last frequency is 1 / max_period
        freqs = self.max_period ** (-torch.arange(half, device=delta.device, dtype=torch.float32) / (half - 1))
        phases = (self.scale * delta.float())[:, None] * freqs[None]
        return torch.cat([phases.cos(), phases.sin()], dim=-1)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:  # [B] -> [B, 1, d_model]
        emb = self.embedding(delta).to(self.output_proj.weight.dtype)
        return self.output_proj(emb)[:, None]


class ConditionProvider(nn.Module):
    def __init__(self, d_model: int, cfg: ConditionersConfig):
        super().__init__()
        conds = {}
        if cfg.duration_delta:
            conds["duration_delta"] = DurationDeltaConditioner(
                d_model, cfg.duration_delta_dim, cfg.duration_delta_scale, cfg.duration_delta_max_period
            )
        assert conds, "ConditionProvider without conditioners: build None instead"
        self.conditioners = nn.ModuleDict(conds)

    def forward(
        self,
        batch: int = 1,
        duration_delta: float | torch.Tensor = DEFAULT_DURATION_DELTA,
    ) -> torch.Tensor:
        """Summed condition [B, 1, d_model]; scalars are broadcast to the batch."""
        device = next(self.parameters()).device

        def vec(v, dtype):
            t = torch.as_tensor(v, dtype=dtype, device=device)
            return t.expand(batch) if t.ndim == 0 else t

        out = 0
        if "duration_delta" in self.conditioners:
            out = out + self.conditioners["duration_delta"](vec(duration_delta, torch.float32))
        return out
