"""Pronunciation dictionary: a small JSON file the user edits, applied on every run.

    {
      "zalo":   "da lô",            <- the word is REPLACED by this text before the text is read ("zalo" -> "da lô")
      "signal": "sig nal",
      "OTP":    "/ˈoʊ tˈiː pˈiː/"      <- between slashes: these are PHONEMES, spoken as they are (see `donglaotts phonemes`)
    }

* A key is a word or a phrase; it matches whole words, ignoring case ("Zalo", "ZALO" too); the longest key wins.
* A value without slashes is plain text. It is replaced first and then read like the rest of the sentence (numbers and English words
  in it are handled by the normaliser / g2p as usual), so it is the easy way to respell a word.
* A value between slashes is a phoneme string used for exactly that word: use it when respelling does not give the sound you want.
  Get the starting point with `donglaotts phonemes "word"` and edit it.
* A text that is already a `Phonemes` value, or `phonemes=true`, is spoken as it is and the dictionary is not applied.

The dictionary applies to synthesis and to `phonemize()`; the data tools used for training do not use it. Where it is read from:
`set_lexicon(path | dict)`, else the file in the environment variable `DONGLAOTTS_LEXICON`, else `lexicon.json` in the current folder
(the server: `--lexicon`). The file is read again whenever it changes, so an edit applies to the next sentence without a restart.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path


class Lexicon:
    def __init__(self, entries: dict[str, str] | None = None):
        self.entries: dict[str, str] = {}
        for k, v in (entries or {}).items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError(f"lexicon entries must be text -> text, got {k!r}: {v!r}")
            k, v = " ".join(k.split()), v.strip()
            if not k:
                raise ValueError("lexicon: empty word")
            if not v:
                raise ValueError(f"lexicon: {k!r} has an empty replacement")
            self.entries[k] = v
        self._phones = {k.casefold(): v[1:-1].strip() for k, v in self.entries.items() if self._is_phonemes(v)}
        self._text = {k.casefold(): v for k, v in self.entries.items() if not self._is_phonemes(v)}
        keys = sorted({k.casefold() for k in self.entries}, key=len, reverse=True)
        self._rx = (
            re.compile(r"(?<!\w)(" + "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in keys) + r")(?!\w)", re.I)
            if keys
            else None
        )

    @staticmethod
    def _is_phonemes(v: str) -> bool:
        return len(v) >= 3 and v[0] == "/" and v[-1] == "/"

    def __bool__(self) -> bool:
        return bool(self.entries)

    @classmethod
    def load(cls, path: str | Path) -> Lexicon:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f'{path}: expected a JSON object like {{"zalo": "da lô"}}')
        return cls(data)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)

    def apply_text(self, text: str) -> str:
        """Only the plain-text replacements ("zalo" -> "da lô")."""
        if not self._rx or not self._text:
            return text
        return self._rx.sub(lambda m: self._text.get(" ".join(m.group(0).split()).casefold(), m.group(0)), text)

    def phonemize(self, text: str, read: Callable[[str], str]) -> str:
        """Phonemes of `text`: replace the plain-text entries, read the stretches in between with `read(segment)` and put the phoneme
        entries in place. Without a matching phoneme entry this is `read(text with replacements)`."""
        text = self.apply_text(text)
        if not self._rx or not self._phones:
            return read(text)
        parts: list[str] = []
        pos = 0
        for m in self._rx.finditer(text):
            key = " ".join(m.group(0).split()).casefold()
            if key not in self._phones:
                continue
            before = text[pos : m.start()].strip()
            if before:
                parts.append(read(before))
            parts.append(self._phones[key])
            pos = m.end()
        rest = text[pos:].strip()
        if rest:
            if parts and re.fullmatch(r"[.,!?…;:]+", rest):  # closing punctuation sticks to the word before it
                parts[-1] += rest
            else:
                parts.append(read(rest))
        return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------------------------------------- the active dictionary
_lock = threading.Lock()
_explicit: Lexicon | str | None = None  # set_lexicon(): a Lexicon, or a path that is re-read when it changes
_cache: dict = {"path": None, "stamp": None, "lex": Lexicon()}


def set_lexicon(source: str | Path | dict | Lexicon | None) -> None:
    """Use this dictionary from now on: a file path (re-read when it changes), a dict, a Lexicon, or None to go back to the default
    (`DONGLAOTTS_LEXICON`, else `lexicon.json` in the current folder). `set_lexicon({})` turns the dictionary off."""
    global _explicit
    with _lock:
        _explicit = (
            Lexicon(source)
            if isinstance(source, dict)
            else (str(source) if isinstance(source, (str, Path)) else source)
        )
        _cache.update(path=None, stamp=None, lex=Lexicon())


def lexicon_path() -> Path | None:
    """The file in use (it may not exist yet), None when a dict / Lexicon was set."""
    if isinstance(_explicit, Lexicon):
        return None
    if isinstance(_explicit, str):
        return Path(_explicit)
    env = os.environ.get("DONGLAOTTS_LEXICON")
    return Path(env) if env else Path("lexicon.json")


def get_lexicon() -> Lexicon:
    """The active dictionary (empty when there is none); a file that changed on disk is loaded again."""
    if isinstance(_explicit, Lexicon):
        return _explicit
    path = lexicon_path()
    try:
        stamp = (path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        return Lexicon()
    with _lock:
        if _cache["path"] != str(path) or _cache["stamp"] != stamp:
            _cache.update(path=str(path), stamp=stamp, lex=Lexicon.load(path))
        return _cache["lex"]
