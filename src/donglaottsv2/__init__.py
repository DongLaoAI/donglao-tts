"""DongLao-TTS v2: v1 plus a speaker embedding (voice timbre is closer to the reference). Shares codec, phonemes, text
processing, lexicon, server and training loop with `donglaotts`; this package holds what is new in v2.

`DongLaoTTSv2` is imported on first use, so that `donglaottsv2.voice` and the ONNX runtime work without PyTorch.
"""

__all__ = ["DongLaoTTSv2"]


def __getattr__(name: str):
    if name == "DongLaoTTSv2":
        from donglaottsv2.inference import DongLaoTTSv2

        return DongLaoTTSv2
    raise AttributeError(name)
