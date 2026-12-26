"""Manifest entry and batch containers."""

import logging
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass
class Entry:
    path: str
    duration: float
    transcript: str
    words: list[dict[str, Any]] | None = None  # [{"word", "start", "end"}] from align_data
    start: float = 0.0  # offset of the utterance inside the audio file (long recordings)
    # Packed store (prepare_data): shard id, [offset, frames] of the full-utterance latents in the
    # shard's lat.bin, and {cut_frame: [offset, frames]} of the cold-start stitch latents in stitch.bin.
    pack: int | None = None
    lat: list[int] | None = None
    stitch: dict[str, list[int]] | None = None
    row: int = -1  # global line index in the manifest (row key of the phoneme tables)


@dataclass
class Batch:
    audio: torch.Tensor  # [B, 1, samples], zero-padded
    num_audio_frames: torch.Tensor  # [B] valid codec frames per sample
    text_tokens: list[torch.Tensor]  # ragged, one [L_b] long tensor per sample
    voice_audio: torch.Tensor  # [B, 1, prompt_samples]
    num_voice_prompt_frames: torch.Tensor  # [B] valid codec frames of each voice prompt
    tail_latents: torch.Tensor | None = None
    prompt_latents: torch.Tensor | None = None
    speaker: torch.Tensor | None = None  # [B, 256] speaker embeddings (v2 runs, data.speaker_emb)
