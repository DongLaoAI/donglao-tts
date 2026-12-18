"""Text helpers for synthesis: sentence splitting of long inputs."""

import re
import threading

from donglaotts.lexicon import get_lexicon


class Phonemes(str):
    """A phoneme string (the output of sea-g2p) to be spoken as it is: no normalisation, no g2p, no sentence splitting.

    Use it to fix a mispronounced word: `ph = phonemize("...")`, edit the string (or take the reading from sea-g2p yourself),
    then `tts.synthesize(Phonemes(ph), voice)`. One Phonemes value = one utterance (about 20 s at most); end it with '.' like a sentence."""


_lock = threading.Lock()
_engines: dict = {}
_VI_CHARS = frozenset("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")


def phonemize(text: str, lang: str = "auto") -> Phonemes:
    """The phonemes the model would read for `text` (sea-g2p; `pip install sea-g2p`), after the pronunciation dictionary (`donglaotts.lexicon`). lang: "vi" | "en" | "auto" (vi if the text has a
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

    def read(segment: str) -> str:
        if lang == "vi":
            return " ".join(g2p.convert(norm.normalize(segment)).split())
        return " ".join(r.strip() for r in g2p.convert(segment.split()) if r.strip())

    return Phonemes(get_lexicon().phonemize(text, read))


_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_CLAUSE = re.compile(r"(?<=[,;:])\s+")

# Default silence put between two chunks, by what ended the first one (milliseconds). The model stops right after the last word of a
# chunk (its trailing frames are cut), so this is the whole gap the listener hears. Everyone can change it: `pauses={"sentence": 500}`
# (Python), `pause_sentence_ms` (REST API), `--pause-sentence` (CLI), or one flat `pause_ms` for every boundary.
PAUSE_MS = {"paragraph": 700.0, "sentence": 400.0, "clause": 220.0, "word": 80.0}
MAX_PAUSE_MS = 5000.0
_MIN_CHUNK = 12  # a shorter sentence ("Vâng.", "Dạ.") is joined with the next one: a one-word utterance is not stable


def split_chunks(text: str, max_chars: int = 180) -> list[tuple[str, str]]:
    """Split a long text into `(chunk, boundary)` pairs, one chunk per sentence. `boundary` says what ended the chunk
    ("paragraph" = line break, "sentence" = . ! ? …, "clause" = , ; : inside a sentence longer than `max_chars`, "word" = cut at a
    space); `PAUSE_MS[boundary]` is the silence to put after it. A sentence longer than `max_chars` is cut on commas first, then on
    spaces, and its clauses are packed into chunks of at most `max_chars`. The model is trained on single utterances of up to ~30 s,
    so each chunk is synthesised separately with the same voice prompt."""
    pieces: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    for para in paragraphs:
        sentences = [x.strip() for x in _SENTENCE_END.split(para) if x.strip()]
        for si, sent in enumerate(sentences):
            end = "paragraph" if si == len(sentences) - 1 else "sentence"
            if len(sent) <= max_chars:
                pieces.append((sent, end))
                continue
            clauses = [c.strip() for c in _CLAUSE.split(sent) if c.strip()]
            parts: list[tuple[str, str]] = []  # (clause or word run, boundary after it)
            for ci, c in enumerate(clauses):
                kind = "clause" if ci < len(clauses) - 1 else end
                if len(c) > max_chars:  # no punctuation to cut on: split on spaces
                    buf = ""
                    for w in c.split():
                        if buf and len(buf) + 1 + len(w) > max_chars:
                            parts.append((buf, "word"))
                            buf = w
                        else:
                            buf = f"{buf} {w}".strip()
                    c = buf
                parts.append((c, kind))
            cur, cur_kind = "", end
            for c, kind in parts:
                if cur and len(cur) + 1 + len(c) > max_chars:
                    pieces.append((cur, cur_kind))
                    cur = c
                else:
                    cur = f"{cur} {c}".strip()
                cur_kind = kind
            if cur:
                pieces.append((cur, cur_kind))
    chunks: list[tuple[str, str]] = []
    carry = ""
    for chunk, kind in pieces:
        if carry:
            chunk = f"{carry} {chunk}"
            carry = ""
        if len(chunk) < _MIN_CHUNK:
            carry = chunk
            continue
        chunks.append((chunk, kind))
    if carry:
        if chunks and len(chunks[-1][0]) + 1 + len(carry) <= max_chars:
            chunks[-1] = (f"{chunks[-1][0]} {carry}", chunks[-1][1])
        else:
            chunks.append((carry, "paragraph"))
    return chunks


def split_text(text: str, max_chars: int = 180) -> list[str]:
    """The chunks of `split_chunks` without their boundaries."""
    return [c for c, _ in split_chunks(text, max_chars)]


def pause_after(boundary: str, pause_ms: float | None = None, pauses: dict[str, float] | None = None) -> float:
    """Silence (ms) after a chunk that ended with `boundary`: `pause_ms` for every boundary when given, else `pauses[boundary]`
    when the caller overrode it, else the default `PAUSE_MS[boundary]`. Values are clamped to 0..5000 ms."""
    if pause_ms is not None:
        v = float(pause_ms)
    else:
        v = float((pauses or {}).get(boundary, PAUSE_MS[boundary]))
    return min(max(v, 0.0), MAX_PAUSE_MS)


def check_pauses(pauses: dict[str, float] | None) -> dict[str, float] | None:
    """Validate a `pauses` dict (keys paragraph / sentence / clause / word, milliseconds >= 0)."""
    for k, v in (pauses or {}).items():
        if k not in PAUSE_MS:
            raise ValueError(f"unknown pause {k!r}; choose from {sorted(PAUSE_MS)}")
        if v is not None and not (0 <= float(v) <= MAX_PAUSE_MS):
            raise ValueError(f"pause {k!r} must be 0..{MAX_PAUSE_MS:g} ms")
    return {k: float(v) for k, v in (pauses or {}).items() if v is not None} or None
