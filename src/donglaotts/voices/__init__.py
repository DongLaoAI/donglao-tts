"""Built-in preset voices: named reference voices you can use without recording anything.

    from donglaotts.voices import presets, load_preset
    for p in presets(): print(p["id"], p["name"], p["gender"], p["age"], p["region"] or "?")
    voice = DongLaoTTS.load_voice("preset:hoang-nam")   # torch tensor; OnnxTTS.load_voice("preset:...") gives numpy
    voice = load_preset("hoang-nam")                    # numpy [frames, 64]: also what CppTTS takes

Every preset is the voice prompt (first 5 s) of a synthetic reference speaker, so no real person's voice is included. `region` is "bac" (Northern),
"trung" (Central), "nam" (Southern) or "" (not labelled yet): the bank the voices come from has no regional label, so it is set by listening (the web UI has a
"Vùng miền" selector that stores your choice in the voices folder, or edit `presets.json`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent
REGIONS = ("", "bac", "trung", "nam")
REGION_VI = {"": "Chưa gán", "bac": "Bắc", "trung": "Trung", "nam": "Nam"}


def presets(overrides: dict[str, str] | None = None) -> list[dict]:
    """All presets (dicts: id, name, gender, age, pitch, region, ...). `overrides` maps id -> region and replaces the packaged label."""
    path = DIR / "presets.json"
    if not path.exists():
        return []
    out = json.loads(path.read_text(encoding="utf-8"))["voices"]
    for p in out:
        if overrides and p["id"] in overrides:
            p["region"] = overrides[p["id"]]
    return out


def preset_ids() -> list[str]:
    return [p["id"] for p in presets()]


def _check(voice_id: str) -> str:
    if voice_id not in preset_ids():
        raise KeyError(f"unknown preset voice {voice_id!r}; available: {preset_ids()}")
    return voice_id


def load_preset(voice_id: str) -> np.ndarray:
    """Voice prompt latents [frames, 64] float32 of a preset (the same format as `save_voice` / `load_voice`)."""
    return np.load(DIR / f"{_check(voice_id)}.npy").astype(np.float32)


def preset_audio_path(voice_id: str) -> Path:
    """The reference clip (flac, 24 kHz) the preset was made from, for listening."""
    return DIR / f"{_check(voice_id)}.flac"
