"""ONNX Runtime inference of the exported student (no PyTorch needed at run time): `OnnxTTS`.

Export with `donglaotts export-onnx`; needs `pip install "donglaotts[export]"` to export, `"donglaotts[onnx]"` to run. Imports are lazy so `import donglaotts.onnx.export`
does not require onnxruntime.
"""

__all__ = ["OnnxTTS", "PhonemeFrontend", "VoiceEncoder"]


def __getattr__(name: str):
    if name == "OnnxTTS":
        from .runtime import OnnxTTS

        return OnnxTTS
    if name == "VoiceEncoder":
        from .encoder import VoiceEncoder

        return VoiceEncoder
    if name == "PhonemeFrontend":
        from .frontend import PhonemeFrontend

        return PhonemeFrontend
    raise AttributeError(name)
