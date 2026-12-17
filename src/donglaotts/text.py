"""Text helpers for synthesis: sentence splitting of long inputs."""

import re
import threading


class Phonemes(str):
    """A phoneme string (the output of sea-g2p) to be spoken as it is: no normalisation, no g2p, no sentence splitting.

    Use it to fix a mispronounced word: `ph = phonemize("...")`, edit the string (or take the reading from sea-g2p yourself),
    then `tts.synthesize(Phonemes(ph), voice)`. One Phonemes value = one utterance (about 20 s at most); end it with '.' like a sentence."""


_lock = threading.Lock()
_engines: dict = {}
_VI_CHARS = frozenset("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


def phonemize(text: str, lang: str = "auto") -> Phonemes:
    """The phonemes the model would read for `text` (sea-g2p; `pip install sea-g2p`). lang: "vi" | "en" | "auto" (vi if the text has a
    Vietnamese letter). Vietnamese text is normalised first (numbers, dates, units spoken out) and read as a whole sentence, so English
    words inside it get English phonemes. Text is returned as a Phonemes value: print it, edit it, pass it back to synthesize."""
    with _lock:
        if not _engines:
            try:
                from sea_g2p import G2P, Normalizer
            except ImportError as exc:
                raise ImportError("phonemize needs sea-g2p: pip install sea-g2p==0.10.0") from exc
            _engines["g2p"], _engines["norm"] = G2P(lang="vi"), Normalizer(lang="vi")
    g2p, norm = _engines["g2p"], _engines["norm"]
    if lang == "auto":
        lang = "vi" if any(c in _VI_CHARS for c in text.lower()) else "en"
    if lang == "vi":
        return Phonemes(" ".join(g2p.convert(norm.normalize(text)).split()))
    words = text.split()
    return Phonemes(" ".join(r.strip() for r in g2p.convert(words) if r.strip()))


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
_CLAUSE = re.compile(r"(?<=[,;:])\s+")


def split_text(text: str, max_chars: int = 180) -> list[str]:
    """Split a long text into chunks of at most ~`max_chars` characters, on sentence ends first, then on commas
    (then on spaces). Short sentences are merged so chunks are not tiny. The model is trained on single utterances
    of up to ~30 s, so each chunk is synthesised separately with the same voice prompt."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text.strip()) if s and s.strip()]
    pieces: list[str] = []
    for s in sentences:
        if len(s) <= max_chars:
            pieces.append(s)
            continue
        clauses = [c.strip() for c in _CLAUSE.split(s) if c.strip()]
        cur = ""
        for c in clauses:
            if len(c) > max_chars:  # no punctuation to cut on: split on spaces
                words, buf = c.split(), ""
                for w in words:
                    if buf and len(buf) + 1 + len(w) > max_chars:
                        pieces.append(buf)
                        buf = w
                    else:
                        buf = f"{buf} {w}".strip()
                c = buf
            if cur and len(cur) + 1 + len(c) > max_chars:
                pieces.append(cur)
                cur = c
            else:
                cur = f"{cur} {c}".strip()
        if cur:
            pieces.append(cur)
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1]) + 1 + len(p) <= max_chars // 2:
            chunks[-1] = f"{chunks[-1]} {p}"
        else:
            chunks.append(p)
    return chunks
