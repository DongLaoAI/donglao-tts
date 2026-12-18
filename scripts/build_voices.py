"""Build the built-in voice library (src/donglaotts/voices/) from a folder of reference clips.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/build_voices.py --src /path/to/donglao_voice_final

`--src` holds one `<id>.wav` per voice and a `metadata.json`: a list of {"slug": id, "new_name": display name, "desc": "Giọng nữ miền Bắc",
"lang": "vi"|"en"} (other keys, such as the paths of the sources, are ignored and never copied). Output:

    voices.npz       voice prompt latents, one float32 array [frames, 64] per id (what `encode_voice` returns for the clip)
    voices.json      id, name, gender, lang, region, desc of every voice (the order is the order of the library)
    audio/<id>.mp3   the part of the clip the prompt is made from (<= 5 s, ended at a pause), for listening (~20 KB each)

The old library is replaced, not merged. Clips are read as they are: no resampling beyond 24 kHz mono, no loudness change.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from donglaotts import DongLaoTTS
from donglaotts.prompt import trim_prompt
from donglaotts.resample import resample

REGION = {"Bắc": "bac", "Trung": "trung", "Nam": "nam"}


def parse(entry: dict) -> dict:
    desc = entry["desc"].strip()
    gender = "female" if re.search(r"\bnữ\b", desc) else "male" if re.search(r"\bnam\b", desc) else ""
    m = re.search(r"miền (Bắc|Trung|Nam)", desc)
    if not gender:
        raise ValueError(f"cannot read the gender of {entry['slug']!r} from {desc!r}")
    return {
        "id": entry["slug"],
        "name": entry["new_name"],
        "gender": gender,
        "lang": entry["lang"],
        "region": REGION[m.group(1)] if m else "",
        "desc": desc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with <id>.wav and metadata.json")
    ap.add_argument("--weights", default="weights/v1")
    ap.add_argument("--out", default="src/donglaotts/voices")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    entries = [parse(e) for e in json.loads((src / "metadata.json").read_text(encoding="utf-8"))]
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate voice ids in metadata.json")
    missing = [i for i in ids if not (src / f"{i}.wav").exists()]
    if missing:
        sys.exit(f"missing clips: {missing[:5]} ...")
    entries.sort(key=lambda e: (e["lang"] != "vi", e["gender"], e["region"] == "", e["name"]))

    tts = DongLaoTTS.from_pretrained(a.weights, variant="student", device=a.device)
    if out.exists():
        for p in (
            list(out.glob("*.npy"))
            + list(out.glob("*.flac"))
            + list(out.glob("*.npz"))
            + [out / "presets.json", out / "voices.json"]
        ):
            p.unlink(missing_ok=True)
        shutil.rmtree(out / "audio", ignore_errors=True)
    (out / "audio").mkdir(parents=True, exist_ok=True)

    latents = {}
    for i, e in enumerate(entries):
        wav, sr = sf.read(src / f"{e['id']}.wav", dtype="float32", always_2d=True)
        w24 = resample(wav.mean(1), sr, 24000).astype(np.float32) if sr != 24000 else wav.mean(1).astype(np.float32)
        latents[e["id"]] = tts.encode_voice(w24, sample_rate=24000).numpy().astype(np.float32)
        clip = trim_prompt(w24, 24000, 5.0, tts.codec.frame_size)
        with sf.SoundFile(
            out / "audio" / f"{e['id']}.mp3",
            "w",
            samplerate=24000,
            channels=1,
            format="MP3",
            bitrate_mode="VARIABLE",
            compression_level=0.8,
        ) as f:
            f.write(clip)
        if i % 50 == 0:
            print(f"{i}/{len(entries)} {e['id']:16s} frames {len(latents[e['id']])}", flush=True)
    np.savez_compressed(out / "voices.npz", **latents)
    (out / "voices.json").write_text(
        json.dumps({"version": 2, "voices": entries}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{len(entries)} voices -> {out}")


if __name__ == "__main__":
    main()
