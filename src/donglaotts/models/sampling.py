"""Batched sampling from a FlowLMModel: the one inference engine (training samples, the Python API and the server use it)."""

from collections.abc import Iterator
from functools import partial

import torch

from donglaotts.models.flow_lm import FlowLMModel, lsd_decode
from donglaotts.modules.stateful_module import ModelState, increment_steps, init_states, set_state_padding


@torch.no_grad()
def generate_iter(
    fl: FlowLMModel,
    text_tokens: list[torch.Tensor],  # per-row token tensors, lengths may differ
    voice_latents: list[torch.Tensor],  # per-row [Tv, C], lengths may differ
    max_frames: int = 375,
    temp: float = 0.8,
    n_steps: int = 1,
    cfg_coef: float = 1.0,
    eos_threshold: float = -1.0,
    eos_countdown: int = 1,
    noises: list[torch.Tensor] | None = None,  # if given, collects each step's [B, C] noise
    eos_trace: list[torch.Tensor] | None = None,  # if given, collects each step's [B] EOS logit
) -> Iterator[tuple[torch.Tensor, list[bool], int]]:
    """Sample a batch of utterances with arbitrary prefix lengths, one frame per step.

    Yields (latent [B, C] RAW (not yet * emb_std + emb_mean), emit [B] python bools, step): `emit[b]` is False once row b has finished (its
    frame must be dropped). Stops when every row has finished or after max_frames. One host sync per step (the emit list).

    Rows are right-aligned (padded on the left) so every row's first audio
    frame lands on the same step; the padding is masked out via the
    per-row `pad` entry in the streaming state.
    """
    device = fl.bos_emb.device
    B = len(text_tokens)

    rows = []
    for tokens, voice in zip(text_tokens, voice_latents, strict=True):
        t_emb = fl.text_prefix(fl.conditioner(tokens[None].to(device))[0])
        v_emb = fl.voice_prefix(voice.to(device))
        rows.append(torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0))
    widths = [r.shape[0] for r in rows]
    width = max(widths)
    cond = torch.zeros(B, width, rows[0].shape[-1], device=device, dtype=rows[0].dtype)
    for b, r in enumerate(rows):
        cond[b, width - r.shape[0] :] = r  # right-align
    pad_cond = torch.tensor([width - w for w in widths], device=device, dtype=torch.long)

    prefixes = [cond]
    pads = [pad_cond]
    if cfg_coef != 1.0:
        prefixes.append(fl.bos_before_voice.expand(B, -1, -1))
        pads.append(torch.zeros(B, device=device, dtype=torch.long))

    states: list[ModelState] = []
    for p, pd in zip(prefixes, pads, strict=True):
        st = init_states(fl, B, p.shape[1] + max_frames + 2)
        set_state_padding(st, pd)
        states.append(st)
    head = fl.head_net(voice_latents)
    first_step = True  # the prefixes are fed along with the first latent

    def run(x_lat: torch.Tensor) -> torch.Tensor:
        nonlocal first_step
        zs = []
        for i, st in enumerate(states):
            inp = fl.embed_audio(x_lat)
            if first_step:
                inp = torch.cat([prefixes[i], inp], dim=1)
            out = fl.out_norm(fl.transformer(inp, st))
            if fl.z_proj is not None:
                out = fl.z_proj(out)
            increment_steps(fl, st, increment=inp.shape[1])
            zs.append(out[:, -1].float())
        first_step = False
        return zs[0] if len(zs) == 1 else zs[1] + cfg_coef * (zs[0] - zs[1])

    x_lat = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    countdown = torch.full((B,), -1, device=device, dtype=torch.long)
    for t in range(max_frames):
        z = run(x_lat)
        noise = temp**0.5 * torch.randn(B, fl.ldim, device=device, dtype=z.dtype)
        if noises is not None:
            noises.append(noise)
        # v2 since 1.2.0: the head also reads the previous frame (none for the first one)
        prev = {"prev": x_lat[:, 0].to(z.dtype)} if t and getattr(fl.flow_net, "prev_dim", 0) else {}
        latent = lsd_decode(partial(head, z, **prev), noise, n_steps)
        eos_logit = fl.out_eos(z).squeeze(-1)
        if eos_trace is not None:
            eos_trace.append(eos_logit.float())
        fired = (eos_logit > eos_threshold) & (countdown < 0)
        countdown = torch.where(fired, torch.full_like(countdown, eos_countdown), countdown)
        countdown = torch.where(countdown > 0, countdown - 1, countdown)
        done = countdown == 0
        emit = (~done).tolist()
        if not any(emit):
            return
        yield latent, emit, t
        x_lat = latent[:, None, :].to(fl.bos_emb.dtype)


@torch.no_grad()
def generate(
    fl: FlowLMModel, text_tokens: list[torch.Tensor], voice_latents: list[torch.Tensor], max_frames: int = 375, **kw
) -> list[torch.Tensor]:
    """All frames of a batch of utterances at once: one [frames, C] tensor per row (see `generate_iter` for the arguments)."""
    B = len(text_tokens)
    device = fl.bos_emb.device
    frames: list[torch.Tensor] = []
    ends = [0] * B
    for latent, emit, _t in generate_iter(fl, text_tokens, voice_latents, max_frames, **kw):
        frames.append(latent)
        for b, e in enumerate(emit):
            ends[b] += e
    if not frames:  # every row emitted EOS on the first step
        return [torch.zeros(0, fl.ldim, device=device) for _ in range(B)]
    stacked = torch.stack(frames, dim=1)
    return [stacked[b, : ends[b]] * fl.emb_std + fl.emb_mean for b in range(B)]
