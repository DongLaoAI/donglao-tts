"""Row assembly for TrainableTTS: the padded
[bos_prefix, voice, text, bos, audio] training sequences.

Pure input plumbing (CFG dropout draws, host-side length math, scatter
placement) with no learnable logic of its own.
"""

import torch
import torch.nn.functional as F

from donglaotts.models.flow_lm import FlowLMModel

from ..args import TrainArgs


def build_sequences_with_conditions(
    args: TrainArgs,
    normalized_latents: torch.Tensor,
    text_tokens: list[torch.Tensor],
    voice_latents: torch.Tensor,
    cfg_dropout: bool,
    fl: FlowLMModel,
    num_voice_prompt_frames: torch.Tensor | None = None,
    force_null: bool = False,
    speaker: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble per-sample [beginning_of_prefix, voice_conditioning,
    text_conditioning, beginning_of_sequence, target_audio] rows,
    right-padded to equal length.

    v2 (a model with `lm_speaker_proj`): one speaker token sits between the BOS and the voice latents and is kept or
    dropped together with them.

    v2 with separators (a model with `spk_end_emb`):
    [bos, speaker, speaker_end, voice, voice_end, text, text_end, bos latent, audio...]. Each separator goes with its
    segment, so the null branch stays [bos].

    Fully tensorized (no per-row python ints): scatter-placement from
    tensor offsets, so the whole forward stays traceable and returns
    prefix lengths as a tensor. Padding sits after the audio, so with
    causal attention it never leaks into valid positions.
    """
    B = normalized_latents.shape[0]
    device = normalized_latents.device
    bos = fl.bos_emb.view(1, 1, -1).expand(B, 1, -1)
    audio_in = torch.cat([bos, normalized_latents[:, :-1]], dim=1)
    audio_emb = fl.embed_audio(audio_in)  # input_linear + Phonon's global conditions (if any)
    dtype = audio_emb.dtype
    voice_emb = F.linear(voice_latents.to(fl.voice_proj_weight.dtype), fl.voice_proj_weight)
    Tv = voice_emb.shape[1]
    T_audio = audio_emb.shape[1]

    # Keep decisions, lengths, and the padded-buffer size are all computed
    # host-side: text_tokens and num_voice_prompt_frames arrive on CPU, and the dropout
    # draws use CPU RNG -- so shaping the buffer costs zero device syncs
    # (an int() on a CUDA tensor would stall CPU run-ahead every step).
    if force_null:
        keep_voice_prob, keep_text_prob = 0.0, 0.0
    elif cfg_dropout:
        keep_voice_prob, keep_text_prob = 1 - args.voice_dropout, 1 - args.text_dropout
    else:
        keep_voice_prob, keep_text_prob = 1.0, 1.0
    # torch.rand is in [0, 1), so prob 1.0 keeps every row and 0.0 keeps none.
    keep_voice_cpu = torch.rand(B) < keep_voice_prob
    keep_text_cpu = torch.rand(B) < keep_text_prob

    if num_voice_prompt_frames is not None:
        v_len_cpu = num_voice_prompt_frames.cpu().long().clamp(max=Tv) * keep_voice_cpu
    else:
        v_len_cpu = torch.full((B,), Tv, dtype=torch.long) * keep_voice_cpu

    # Batched text embedding over padded tokens (LUT lookup; pad id is the
    # reserved padding bin and its embeddings are never placed).
    text_lens_cpu = torch.tensor([t.shape[0] for t in text_tokens])
    Lmax = int(text_lens_cpu.max())
    pad_id = fl.conditioner.embed.num_embeddings - 1
    text_pad_cpu = torch.full((B, Lmax), pad_id, dtype=torch.long)
    for b, t in enumerate(text_tokens):
        text_pad_cpu[b, : t.shape[0]] = t
    text_emb = fl.conditioner(text_pad_cpu.to(device)).to(dtype)
    t_len_cpu = text_lens_cpu * keep_text_cpu

    proj = getattr(fl, "lm_speaker_proj", None)
    if proj is not None and speaker is None:
        raise ValueError("this model has a speaker token: the batch has no speaker embeddings (data.speaker_emb)")
    s_len_cpu = keep_voice_cpu.long() if proj is not None else torch.zeros(B, dtype=torch.long)
    sep = getattr(fl, "separators", False)
    if sep:
        s_len_cpu = 2 * s_len_cpu  # speaker + speaker_end
    v_sep_cpu = (v_len_cpu > 0).long() if sep else torch.zeros(B, dtype=torch.long)
    t_sep_cpu = (t_len_cpu > 0).long() if sep else torch.zeros(B, dtype=torch.long)

    prefix_lengths_cpu = 1 + s_len_cpu + v_len_cpu + v_sep_cpu + t_len_cpu + t_sep_cpu
    max_len = int((prefix_lengths_cpu + T_audio).max())
    v_len, t_len, s_len = v_len_cpu.to(device), t_len_cpu.to(device), s_len_cpu.to(device)
    v_sep, t_sep = v_sep_cpu.to(device), t_sep_cpu.to(device)
    prefix_lengths = prefix_lengths_cpu.to(device)
    x = torch.zeros(B, max_len, audio_emb.shape[-1], device=device, dtype=dtype)

    # bos_before_voice at position 0 of every row.
    x[:, 0] = fl.bos_before_voice[0].to(dtype)
    rows = torch.arange(B, device=device)
    # voice: positions 1+s_len .. 1+s_len+v_len
    vpos = 1 + s_len[:, None] + torch.arange(Tv, device=device)[None, :]
    vmask = torch.arange(Tv, device=device)[None, :] < v_len[:, None]
    x[rows[:, None].expand(-1, Tv)[vmask], vpos[vmask]] = voice_emb.to(dtype)[vmask]
    # text: the t_len positions after the voice (and voice_end)
    tpos = 1 + s_len[:, None] + v_len[:, None] + v_sep[:, None] + torch.arange(Lmax, device=device)[None, :]
    tmask = torch.arange(Lmax, device=device)[None, :] < t_len[:, None]
    x[rows[:, None].expand(-1, Lmax)[tmask], tpos[tmask]] = text_emb[tmask]
    # Zero-weighted use of the text embeddings: keeps the text LUT in the
    # autograd graph when every row of a rank's batch drops text (possible
    # under CFG dropout), which find_unused_parameters=False requires.
    x[:, 0] = x[:, 0] + 0.0 * text_emb.sum()
    if proj is not None:
        spk_emb = proj(speaker.to(device, proj.weight.dtype)).to(dtype)  # [B, dim]
        kept = keep_voice_cpu.to(device)
        x[rows[kept], 1] = spk_emb[kept]
        x[:, 0] = x[:, 0] + 0.0 * spk_emb.sum()  # keeps the projection in the graph when every row dropped it
    if sep:
        kept = keep_voice_cpu.to(device)
        x[rows[kept], 2] = fl.spk_end_emb.to(dtype)
        has_v, has_t = v_sep.bool(), t_sep.bool()
        x[rows[has_v], (1 + s_len + v_len)[has_v]] = fl.voice_end_emb.to(dtype)
        x[rows[has_t], (1 + s_len + v_len + v_sep + t_len)[has_t]] = fl.text_end_emb.to(dtype)
        unused = fl.spk_end_emb.sum() + fl.voice_end_emb.sum() + fl.text_end_emb.sum()
        x[:, 0] = x[:, 0] + 0.0 * unused.to(dtype)  # in the graph even when every row dropped a segment
    # audio: positions prefix .. prefix+T_audio (always full)
    apos = prefix_lengths[:, None] + torch.arange(T_audio, device=device)[None, :]
    x[rows[:, None].expand(-1, T_audio).reshape(-1), apos.reshape(-1)] = audio_emb.reshape(-1, audio_emb.shape[-1])
    return x, prefix_lengths, keep_voice_cpu
