"""DongLao-TTS: Vietnamese + English zero-shot voice-cloning text-to-speech (CALM-style flow language model on 64-d codec latents)."""

__version__ = "1.0.1"

from .text import Phonemes, phonemize

__all__ = ["DongLaoTTS", "Phonemes", "Synthesis", "__version__", "phonemize"]


def __getattr__(name: str):  # lazy: `donglaotts.onnx` must work without importing PyTorch
    if name in ("DongLaoTTS", "Synthesis"):
        try:
            from . import inference
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.split(".")[0] in (
                "torch",
                "torchaudio",
                "safetensors",
                "einops",
                "pydantic",
                "scipy",
                "sphn",
            ):
                raise ImportError(
                    f'DongLaoTTS needs PyTorch ({exc.name} is missing): pip install "donglaotts[torch]". '
                    'Without PyTorch use donglaotts.onnx.OnnxTTS (pip install "donglaotts[onnx]").'
                ) from exc
            raise

        return getattr(inference, name)
    raise AttributeError(name)
