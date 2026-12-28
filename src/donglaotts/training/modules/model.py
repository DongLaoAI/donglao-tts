"""Trainable wrapper around the FlowLM: teacher-forced training losses (LSD flow + EOS), depth/CFG distillation
and batched sampling (delegates to models/sampling.py, the one inference engine).

Sequence layout (training and generation are identical):
    [bos_before_voice, voice latents @ voice_proj, text embeddings, audio...]
with the audio stream teacher-forced through input_linear (BOS latent first).
CFG dropout removes the text and/or voice segments entirely.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.models.sampling import generate
from donglaotts.modules.stateful_module import stamp_state_names

from ..args import TrainArgs
from .conditioner import build_sequences_with_conditions
from .samplers import LSD


class TrainableTTS(nn.Module):
    # Frozen teacher for distillation runs, kept out of the submodule registry
    # (see build_models); None otherwise.
    distill_teacher: FlowLMModel | None

    def __init__(self, flow_lm: FlowLMModel, flow: LSD, args: TrainArgs):
        super().__init__()
        self.flow_lm = flow_lm
        self.flow = flow
        self.args = args
        self.__dict__["distill_teacher"] = None  # set by build_models; not a submodule
        stamp_state_names(self.flow_lm)

    @property
    def ldim(self) -> int:
        return self.flow_lm.ldim

    def _update_latent_stats(self, latents: torch.Tensor, mask: torch.Tensor):
        fl = self.flow_lm
        with torch.no_grad():
            sel = latents[mask]
            gamma = self.args.stats_ema_decay
            fl.emb_mean.mul_(gamma).add_(sel.mean(dim=0), alpha=1 - gamma)
            fl.emb_std.mul_(gamma).add_(sel.std(dim=0), alpha=1 - gamma)

    def backbone_z(
        self,
        module: FlowLMModel,
        normalized_latents: torch.Tensor,  # [B, T, C]
        text_tokens: list[torch.Tensor],
        voice_latents: torch.Tensor,
        num_voice_prompt_frames: torch.Tensor | None,
        cfg_dropout: bool,
        force_null: bool = False,
        speaker: torch.Tensor | None = None,
        keep_voice_out: list | None = None,
    ) -> torch.Tensor:
        """Teacher-forced backbone output [B, T, dim]: z[:, t] conditions the heads for frame t."""
        x, prefix_lengths, keep_voice = build_sequences_with_conditions(
            self.args,
            normalized_latents,
            text_tokens,
            voice_latents,
            cfg_dropout=cfg_dropout,
            num_voice_prompt_frames=num_voice_prompt_frames,
            fl=module,
            force_null=force_null,
            speaker=speaker,
        )
        if keep_voice_out is not None:
            keep_voice_out.append(keep_voice)
        out = module.out_norm(module.transformer(x, model_state=None))
        if module.z_proj is not None:
            out = module.z_proj(out)
        T = normalized_latents.shape[1]
        idx = prefix_lengths[:, None] + torch.arange(T, device=out.device)[None, :]
        return out.gather(1, idx[:, :, None].expand(-1, -1, out.shape[-1]))

    def forward(
        self,
        latents: torch.Tensor,  # [B, T, C] raw codec latents
        mask: torch.Tensor,  # [B, T] valid positions
        text_tokens: list[torch.Tensor],
        voice_latents: torch.Tensor,  # [B, Tv, C] raw codec latents
        update_stats: bool = False,
        num_voice_prompt_frames: torch.Tensor | None = None,  # [B] valid voice frames (rest is padding)
        speaker: torch.Tensor | None = None,  # [B, 256] speaker embeddings (v2 models only)
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fl = self.flow_lm
        C = latents.shape[-1]
        if update_stats and self.training:
            self._update_latent_stats(latents, mask)
        prev_dim = getattr(fl.flow_net, "prev_dim", 0)
        if prev_dim:
            # One invalid frame after the longest row: without it that row has no position for its end-of-speech label.
            latents = F.pad(latents, (0, 0, 0, 1))
            mask = F.pad(mask, (0, 1))
        normalized_latents = (latents - fl.emb_mean) / fl.emb_std

        inputs = (normalized_latents, text_tokens, voice_latents, num_voice_prompt_frames)

        keep_voice: list = []
        z = self.backbone_z(
            fl, *inputs, cfg_dropout=self.training, speaker=speaker, keep_voice_out=keep_voice
        )  # [B, T, dim]

        if self.distill_teacher is not None:
            # Latent CFG distillation: the student's backbone regresses onto the
            # teacher's guidance-combined output; flow/EOS heads stay frozen.
            z_t = self.teacher_z(*inputs, speaker=speaker)
            shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
            denom = shifted_mask.sum().clamp(min=1)

            def mse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return ((x - y).square().mean(dim=-1) * shifted_mask).sum() / denom

            loss = mse(z, z_t)
            return loss, {"distill_mse": loss.detach(), "loss": loss.detach()}

        # EOS loss: 1 on the first invalid position, computed over valid
        # positions plus that first invalid one (mask shifted right).
        is_eos = ~mask
        is_eos[:, 0] = False
        eos_logits = fl.out_eos(z).squeeze(-1)
        shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
        eos_loss = is_eos * F.softplus(-eos_logits) + ~is_eos * F.softplus(eos_logits)
        eos_loss = (eos_loss * shifted_mask).sum() / shifted_mask.sum().clamp(min=1)

        # Flow loss on valid positions, optionally with several noise draws per
        # position (flow_batch_multiplier).
        fbm = self.args.flow_batch_multiplier
        z_flat = z.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, z.shape[-1])
        target_flat = normalized_latents.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, C)
        mask_flat = mask.unsqueeze(0).expand(fbm, -1, -1).reshape(-1)
        sel_z = z_flat[mask_flat]
        sel_target = target_flat[mask_flat]
        head_kw: dict = {}
        if prev_dim:
            prev = torch.cat([torch.zeros_like(normalized_latents[:, :1]), normalized_latents[:, :-1]], dim=1)
            has = torch.ones_like(mask)
            has[:, 0] = False
            sel_prev = prev.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, C)[mask_flat]
            sel_has = has.unsqueeze(0).expand(fbm, -1, -1).reshape(-1)[mask_flat]
            head_kw["prev"] = self.augment_prev(sel_prev, sel_has)
        if speaker is not None:
            # Same dropout draw as the backbone prefix: a row without a voice prompt has no speaker either.
            spk = speaker.to(z.dtype) * keep_voice[0].to(z.device, z.dtype)[:, None]
            spk_flat = spk[:, None, :].expand(-1, z.shape[1], -1)
            spk_flat = spk_flat.unsqueeze(0).expand(fbm, -1, -1, -1).reshape(-1, spk.shape[-1])
            head_kw["spk"] = spk_flat[mask_flat]
        head = partial(fl.flow_net, sel_z, **head_kw)
        noise = torch.randn_like(sel_target)
        flow_loss, metrics, _ = self.flow.loss(head, noise, sel_target)
        flow_loss = flow_loss.mean()

        loss = flow_loss + self.args.eos_loss_weight * eos_loss
        # Detach every metric: they are logging-only, and non-detached extra
        # outputs give the compiled backward immutable ZeroTensor grads.
        metrics = {k: v.detach() if torch.is_tensor(v) else v for k, v in metrics.items()}
        metrics.update(flow_loss=flow_loss.detach(), eos_loss=eos_loss.detach(), loss=loss.detach())
        return loss, metrics

    def augment_prev(self, prev: torch.Tensor, has: torch.Tensor) -> torch.Tensor:
        """The head's view of the previous frames [N, C]; frames without history are zeros, as at inference.

        Training mixes in noise of a random strength and sometimes drops the frame: at inference the previous frame is the
        model's own output, and the head must not learn to copy the clean training audio."""
        if self.training:
            level = torch.rand_like(prev[:, :1]) * self.args.head_prev_sigma_max
            has = has & (torch.rand_like(prev[:, 0]) >= self.args.head_prev_drop)
            prev = (1 - level.square()).sqrt() * prev + level * torch.randn_like(prev)
        return torch.where(has[:, None], prev, torch.zeros_like(prev))

    @torch.no_grad()
    def teacher_z(
        self,
        normalized_latents: torch.Tensor,  # [B, T, C]
        text_tokens: list[torch.Tensor],
        voice_latents: torch.Tensor,
        num_voice_prompt_frames: torch.Tensor | None,
        speaker: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The distillation target [B, T, dim]: the teacher's teacher-forced z, guidance-combined."""
        teacher = self.distill_teacher
        assert teacher is not None
        teacher = teacher.to(normalized_latents.device)
        inputs = (normalized_latents, text_tokens, voice_latents, num_voice_prompt_frames)
        z_t = self.backbone_z(teacher, *inputs, cfg_dropout=False, speaker=speaker)
        if self.args.distill_cfg_coef != 1.0:
            z_null = self.backbone_z(teacher, *inputs, cfg_dropout=False, speaker=speaker, force_null=True)
            z_t = z_null + self.args.distill_cfg_coef * (z_t - z_null)
        return z_t

    @torch.no_grad()
    def generate(self, *args, **kwargs) -> list[torch.Tensor]:
        """Sample utterances (see donglaotts.models.sampling.generate)."""
        was_training = self.training
        self.eval()
        try:
            return generate(self.flow_lm, *args, **kwargs)
        finally:
            self.train(was_training)
