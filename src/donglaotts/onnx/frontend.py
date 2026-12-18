"""Text -> phoneme ids (sea-g2p), identical to donglaotts.phoneme.PhonemeTokenizer.encode but without the training code.

Vietnamese text (has a Vietnamese-only letter) is normalised (numbers, dates, units spoken out; lower case) and read as a whole
sentence, so English words inside it get English phonemes. Text without such a letter is read word by word as English and must
already be in spoken form. `pip install sea-g2p==0.10.0`.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from donglaotts.lexicon import get_lexicon
from donglaotts.text import Phonemes

_VI_CHARS = frozenset("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")
_lock = threading.Lock()


def has_vietnamese(text: str) -> bool:
    return any(c in _VI_CHARS for c in text.lower())


class PhonemeFrontend:
    def __init__(self, vocab_path: str | Path):
        symbols = json.loads(Path(vocab_path).read_text())["symbols"]
        self.symbols = symbols
        self.index = {s: i for i, s in enumerate(symbols)}
        self.dropped = 0
        self._g2p = None
        self._norm = None
        self._cache: dict[str, str] = {}

    def _engines(self):
        if self._g2p is None:
            with _lock:
                if self._g2p is None:
                    try:
                        from sea_g2p import G2P, Normalizer
                    except ImportError as exc:
                        raise ImportError("text input needs sea-g2p: pip install sea-g2p==0.10.0") from exc
                    self._g2p, self._norm = G2P(lang="vi"), Normalizer(lang="vi")
        return self._g2p, self._norm

    def phonemize(self, text: str, lang: str = "auto") -> str:
        """The phonemes of `text`, after the pronunciation dictionary (`donglaotts.lexicon`)."""
        if lang == "auto":
            lang = "vi" if has_vietnamese(text) else "en"
        return get_lexicon().phonemize(text, lambda seg: self._read(seg, lang))

    def _read(self, text: str, lang: str) -> str:
        g2p, norm = self._engines()
        if lang == "vi":
            return " ".join(g2p.convert(norm.normalize(text)).split())
        words = text.split()
        todo = list({w for w in words if w not in self._cache})
        if todo:
            for w, r in zip(todo, g2p.convert(todo)):
                self._cache[w] = r.strip()
        return " ".join(r for r in (self._cache[w] for w in words) if r)

    def prepare(self, text: str) -> str:
        """The text as the model reads it: a final '.' is added when missing (training transcripts end with punctuation)."""
        t = text.strip()
        return t + "." if t and t[-1] not in ".!?…\"'" else t

    def encode(self, text: str) -> np.ndarray:
        """-> int64 [1, T]"""
        phones = text if isinstance(text, Phonemes) else self.phonemize(self.prepare(text))
        ids = [self.index[c] for c in phones if c in self.index]
        self.dropped += len(phones) - len(ids)
        return np.asarray(ids, dtype=np.int64)[None]
