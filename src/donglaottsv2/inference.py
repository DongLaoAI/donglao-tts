"""DongLao-TTS v2 inference: the v1 API (`donglaotts.DongLaoTTS`) with a speaker embedding in every voice.

    from donglaottsv2 import DongLaoTTSv2
    tts = DongLaoTTSv2.from_pretrained("weights/v2", variant="student")
    voice = tts.encode_voice("reference.wav")        # [4 + frames, 64]: speaker embedding + prompt latents
    tts.synthesize("Xin chào các bạn.", voice).save("out.wav")

`DongLaoTTS.from_pretrained` returns this class by itself when the release is a v2 release. Synthesis, batching, streaming,
text splitting and the pronunciation dictionary are exactly the v1 code.
"""

from pathlib import Path

import numpy as np
import torch

from donglaotts.inference import DongLaoTTS
from donglaottsv2.speaker import FbankECAPAStudent, embed_wav, load_speaker_encoder
from donglaottsv2.voice import pack_voice

MAX_SPEAKER_SEC = 30.0  # the speaker embedding reads the whole reference clip, up to this much


class DongLaoTTSv2(DongLaoTTS):
    speaker_voice = True
    default_seed = 42

    def __init__(self, flow_lm, codec, config, device, speaker_encoder: FbankECAPAStudent | None = None):
        super().__init__(flow_lm, codec, config, device)
        if speaker_encoder is None:
            raise ValueError("a v2 model needs its speaker encoder")
        self.speaker_encoder = speaker_encoder.to(self.device).eval()

    @classmethod
    def _load_extras(cls, root: Path) -> dict:
        path = Path(root) / "speaker_encoder"
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"the speaker encoder of DongLao-TTS v2 is not in {path}")
        return {"speaker_encoder": load_speaker_encoder(path)}

    @torch.no_grad()
    def encode_voice(
        self, audio: str | Path | np.ndarray | torch.Tensor, sample_rate: int | None = None
    ) -> torch.Tensor:
        """Voice of a reference clip: [4 + frames, 64]. The prompt latents come from its first 5 s (ended at a pause, as in
        v1), the speaker embedding from the whole clip: a longer clean clip (up to 30 s) gives a steadier timbre."""
        wav, sr = self._read_audio(audio, sample_rate)
        latents = super().encode_voice(wav, sr)
        speaker = embed_wav(self.speaker_encoder, wav[: int(MAX_SPEAKER_SEC * sr)], sr)
        return torch.from_numpy(pack_voice(speaker.cpu().numpy(), latents.numpy()))

    @staticmethod
    def load_voice(path: str | Path) -> torch.Tensor:
        """A built-in voice by its id, `load_voice("bich-tinh")`, or a saved v2 voice file (.npy)."""
        from donglaotts.voices import builtin_id, load_builtin
        from donglaottsv2.voice import check_voice

        voice_id = builtin_id(path)
        if voice_id is not None:
            return torch.from_numpy(load_builtin(voice_id, speaker=True))
        if not Path(path).exists():
            load_builtin(str(path))  # raises KeyError that explains what can be given
        voice = torch.from_numpy(np.load(str(path))).float()
        check_voice(voice)
        return voice
