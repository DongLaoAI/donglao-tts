"""Turn a loader batch into model inputs: (latents, mask, voice-prompt latents, prompt frame counts)."""

import torch

from donglaotts.codec import DongLaoCodec

from .containers import Batch


@torch.no_grad()
def encode_batch(
    codec: DongLaoCodec, batch: Batch, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if batch.tail_latents is not None:
        # packed store (training): latents and prompts were encoded when the dataset was packed
        latents = batch.tail_latents.to(device)
        prompts = batch.prompt_latents.to(device)
    else:
        # audio rows (validation): run the codec encoder on the audio
        latents = codec.encode_to_latent(batch.audio.to(device))
        prompts = codec.encode_to_latent(batch.voice_audio.to(device))
    T = latents.shape[1]
    num_audio_frames = batch.num_audio_frames.to(device).clamp(max=T)
    mask = torch.arange(T, device=device)[None, :] < num_audio_frames[:, None]
    num_voice_prompt_frames = batch.num_voice_prompt_frames.to(device).clamp(max=prompts.shape[1])
    return latents.float(), mask, prompts.float(), num_voice_prompt_frames
