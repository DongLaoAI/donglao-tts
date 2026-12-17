"""Re-encode the built-in preset voices from their source references with the current prompt cut (ended at a pause, faded).

The presets shipped first were made from the first 5.0 s of each reference, cut at an arbitrary point (often inside a word). This keeps the
same speakers, names, scores and region labels and only rewrites <id>.npy (voice prompt latents) and <id>.flac (the audio the prompt is made from).

    CUDA_VISIBLE_DEVICES=1 python3 scripts/refresh_presets.py --bank /path/to/speakers
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from make_samples import to24k  # noqa: E402

from donglaotts import DongLaoTTS  # noqa: E402
from donglaotts.prompt import trim_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", required=True, help="folder of reference speakers (bank.json + audio)")
    ap.add_argument("--weights", default="weights/v1")
    ap.add_argument("--voices", default="src/donglaotts/voices")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    bank, voices = Path(a.bank), Path(a.voices)
    by_id = {s["speaker_id"]: s for s in json.load(open(bank / "bank.json"))["speakers"]}
    meta = json.load(open(voices / "presets.json"))
    tts = DongLaoTTS.from_pretrained(a.weights, variant="student", device=a.device)
    for v in meta["voices"]:
        s = by_id[v["source"]]
        w, sr = sf.read(bank / s["ref_audio"], dtype="float32", always_2d=True)
        w24 = to24k(w.mean(1), sr).astype(np.float32)
        old = np.load(voices / f"{v['id']}.npy")
        new = tts.encode_voice(w24, sample_rate=24000).numpy().astype(np.float32)
        np.save(voices / f"{v['id']}.npy", new)
        sf.write(voices / f"{v['id']}.flac", trim_prompt(w24, 24000), 24000, subtype="PCM_16")
        print(f"{v['id']:14s} frames {len(old)} -> {len(new)}  ref {len(w24) / 24000:.2f} s", flush=True)


if __name__ == "__main__":
    main()
