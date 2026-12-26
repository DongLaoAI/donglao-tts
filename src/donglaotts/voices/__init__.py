"""Built-in voices: ready-made reference voices you can use by their id, without recording anything.

    from donglaotts.voices import voices, voice_ids, load_builtin
    for v in voices(): print(v["id"], v["name"], v["gender"], v["lang"], v["region"] or "?")
    voice = DongLaoTTS.load_voice("bich-tinh")      # just the id; a torch tensor (OnnxTTS.load_voice gives numpy)
    voice = load_builtin("bich-tinh")               # numpy [frames, 64]: also what CppTTS takes

Every voice is the voice prompt (up to 5 s, ended at a pause) of a synthetic reference speaker, so no real person's voice is included.
Each has an `id` (the name you pass), a display `name`, `gender` ("female" / "male"), `lang` ("vi" / "en"), `region` ("bac" Northern,
"trung" Central, "nam" Southern, or "" when the voice is not labelled) and a short `desc`. The latents are in `voices.npz`, a short MP3 clip
of each voice for listening in `audio/<id>.mp3`, the list in `voices.json`.

`DEFAULT_VOICE` is the voice the web UI selects first. A file with the same name wins over a built-in id; the server does not let you save a voice
under a built-in id.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent
DEFAULT_VOICE = "bich-tinh"
REGIONS = ("", "bac", "trung", "nam")
REGION_VI = {"": "Chưa gán", "bac": "Bắc", "trung": "Trung", "nam": "Nam"}


@lru_cache(maxsize=1)
def _catalog() -> tuple[dict, ...]:
    path = DIR / "voices.json"
    if not path.exists():
        return ()
    return tuple(json.loads(path.read_text(encoding="utf-8"))["voices"])


def voices(overrides: dict[str, str] | None = None) -> list[dict]:
    """All built-in voices (dicts: id, name, gender, lang, region, desc). `overrides` maps id -> region and replaces the packaged label."""
    out = [dict(v) for v in _catalog()]
    if overrides:
        for v in out:
            if v["id"] in overrides:
                v["region"] = overrides[v["id"]]
    return out


def voice_ids() -> list[str]:
    return [v["id"] for v in _catalog()]


def has_voice(voice_id: str) -> bool:
    return voice_id in set(voice_ids())


def _check(voice_id: str) -> str:
    if not has_voice(voice_id):
        ids = voice_ids()
        raise KeyError(
            f"unknown voice {voice_id!r}: give the id of a built-in voice ({len(ids)}, e.g. {', '.join(ids[:4])}; "
            "list them with `donglaotts voices`), the name of a saved voice, or the path of a .npy file"
        )
    return voice_id


def load_builtin(voice_id: str, speaker: bool = False) -> np.ndarray:
    """Voice prompt latents [frames, 64] float32 of a built-in voice (the same format as `save_voice` / `load_voice`).
    speaker=True: the DongLao-TTS v2 voice [4 + frames, 64], with the speaker embedding in front (`donglaottsv2.voice`)."""
    with np.load(DIR / "voices.npz") as z:
        latents = z[_check(voice_id)].astype(np.float32)
    if not speaker:
        return latents
    from donglaottsv2.voice import pack_voice

    with np.load(DIR / "speakers.npz") as z:
        return pack_voice(z[voice_id], latents)


def audio_path(voice_id: str) -> Path:
    """The MP3 clip the voice prompt was made from, for listening."""
    return DIR / "audio" / f"{_check(voice_id)}.mp3"


def builtin_id(spec: str | Path) -> str | None:
    """The built-in voice `spec` names, or None: `spec` is a built-in id ("bich-tinh"; the old form "preset:bich-tinh" works too) unless a file
    or folder with that name exists. A name that is neither raises KeyError later, in `load_builtin`."""
    s = str(spec)
    if s.startswith("preset:"):
        return s[7:]
    return s if has_voice(s) and not Path(s).exists() else None


# names of the first version (presets); kept so that old code keeps working
presets = voices
preset_ids = voice_ids
load_preset = load_builtin
preset_audio_path = audio_path
