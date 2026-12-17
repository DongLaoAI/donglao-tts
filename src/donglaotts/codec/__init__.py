"""The frozen 64-d audio codec (CuteTTS VAE encoder + distilled decoder): 24 kHz <-> 12.5 Hz latents."""

from .codec import FRAME_SIZE, DongLaoCodec

__all__ = ["DongLaoCodec", "FRAME_SIZE"]
