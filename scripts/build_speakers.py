"""Speaker embeddings of the built-in voices (DongLao-TTS v2): voices/speakers.npz from voices/audio/<id>.mp3.

    python scripts/build_speakers.py --speaker-encoder weights/v2/pytorch/speaker_encoder
"""

import argparse

import numpy as np
import soundfile as sf
import torch

from donglaotts import voices
from donglaottsv2.speaker import embed_wav, load_speaker_encoder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--speaker-encoder", default="weights/v2/pytorch/speaker_encoder")
    a = ap.parse_args()
    encoder = load_speaker_encoder(a.speaker_encoder, "cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for voice_id in voices.voice_ids():
        wav, sr = sf.read(str(voices.audio_path(voice_id)), dtype="float32", always_2d=True)
        out[voice_id] = embed_wav(encoder, torch.from_numpy(wav.mean(1)), sr).cpu().numpy().astype(np.float32)
    np.savez_compressed(voices.DIR / "speakers.npz", **out)
    print(f"{len(out)} speaker embeddings -> {voices.DIR / 'speakers.npz'}")


if __name__ == "__main__":
    main()
