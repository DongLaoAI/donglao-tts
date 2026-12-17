"""Phoneme text front end (external package `sea-g2p`): text -> phoneme string -> token ids.

Why: the v3 text input used to be a bilingual SentencePiece. English words were cut into arbitrary pieces ("not|ification"),
capitals / digits / names fell out of the (lower-case, spoken-form) Vietnamese training text, and English words inside a
Vietnamese sentence had no consistent pronunciation. sea-g2p turns both languages (with code-switching) into one IPA-like
alphabet, with Vietnamese tones as digits / marks, so the text conditioner sees pronunciation instead of spelling.

Reading rules (measured on the training transcripts, see training/scripts/phonemize_manifest.py):
  * Vietnamese rows: the WHOLE sentence is read at once (sea-g2p decides Vietnamese vs English per word using the sentence:
    "do" in a Vietnamese sentence is `zˈɔ`, alone it is English `dˈuː`). If the reading does not give one token per word the
    row falls back to word-by-word reading.
  * English rows: word by word (a whole-sentence reading sometimes flips an English sentence to Vietnamese rules).
  * Punctuation `, . ? ! -` rides on the words and stays in the output; quotes and dashes standing alone read as nothing.

Training reads precomputed readings from a sidecar (training/dataloader/phone_table.py); `PhonemeTokenizer.encode` runs
sea-g2p live and is used for the periodic samples and for inference. sea-g2p is imported lazily: training from a finished
sidecar does not need it, building the sidecar and synthesising does (`pip install sea-g2p==0.10.0`, already a dependency of this package).
"""

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

SPACE = " "
_VI_CHARS = frozenset("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ")

_lock = threading.Lock()
_engines: dict[str, object] = {}
_word_cache: dict[str, str] = {}


def has_vietnamese(text: str) -> bool:
    """True if the text carries a Vietnamese-only letter (diacritics, đ)."""
    return any(c in _VI_CHARS for c in text.lower())


def engines():
    """(G2P, Normalizer) of sea-g2p, created once per process."""
    if not _engines:
        with _lock:
            if not _engines:
                try:
                    from sea_g2p import G2P, Normalizer
                except ImportError as exc:  # pragma: no cover - environment dependent
                    raise ImportError(
                        "phoneme input needs the external package sea-g2p: pip install sea-g2p==0.10.0"
                    ) from exc
                _engines["g2p"] = G2P(lang="vi")
                _engines["norm"] = Normalizer(lang="vi")
    return _engines["g2p"], _engines["norm"]


def read_word_list(words: list[str]) -> list[str]:
    """Word-by-word readings ('' = the word reads as nothing, e.g. a lone dash). Memoised: a corpus has ~10^5 distinct words."""
    g2p, _ = engines()
    todo = list({w for w in words if w not in _word_cache})
    if todo:
        for w, r in zip(todo, g2p.convert(todo)):
            _word_cache[w] = r.strip()
    return [_word_cache[w] for w in words]


def read_rows(rows: list[list[str]], langs: list[str]) -> tuple[list[list[str]], int]:
    """Readings of many rows (each a list of words): one string per word, '' for a silent word.

    langs[i] is "vi" (whole-sentence reading, word-by-word if the token count does not match) or "en" (word by word).
    Returns (readings, number of Vietnamese rows that fell back to word-by-word)."""
    g2p, _ = engines()
    vi_idx = [i for i, lang in enumerate(langs) if lang == "vi"]
    out: list[list[str] | None] = [None] * len(rows)
    sentences = g2p.convert([" ".join(rows[i]) for i in vi_idx]) if vi_idx else []
    fallback = 0
    for i, s in zip(vi_idx, sentences):
        tokens = s.split()
        if len(tokens) == len(rows[i]):
            out[i] = tokens
        else:
            fallback += 1
    for i, words in enumerate(rows):
        if out[i] is None:
            out[i] = read_word_list(words)
    return out, fallback  # type: ignore[return-value]


def phonemize_text(text: str, lang: str = "auto") -> str:
    """Phoneme string of a text to synthesise.

    lang "vi": normalised (numbers, dates, units, abbreviations spoken out; lower-cased) then read as a sentence, so English
    words inside a Vietnamese sentence get English phonemes. lang "en": read word by word; English input must already be
    in spoken form (the English training transcripts are). "auto" = "vi" when the text has a Vietnamese letter, else "en"."""
    g2p, norm = engines()
    if lang == "auto":
        lang = "vi" if has_vietnamese(text) else "en"
    if lang == "vi":
        return " ".join(g2p.convert(norm.normalize(text)).split())
    return " ".join(r for r in read_word_list(text.split()) if r)


from donglaotts.text import Phonemes  # noqa: E402


class PhonemeTokenizer:
    """One token per phoneme symbol (an IPA codepoint, a tone digit, a punctuation mark or the word space).

    Args:
        nbins: number of symbols (the LUT's n_bins); must equal the vocabulary file's length.
        tokenizer_path: json {"symbols": [...]}, id = index (built by phonemize_manifest.py)."""

    def __init__(self, nbins: int, tokenizer_path: str):
        logger.info("Loading phoneme vocabulary from %s", tokenizer_path)
        symbols = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))["symbols"]
        self._init(nbins, symbols)

    def _init(self, nbins: int, symbols: list[str]) -> None:
        assert nbins == len(symbols), f"phoneme vocabulary has {len(symbols)} symbols but nbins={nbins} was specified"
        assert SPACE in symbols and "." in symbols, "phoneme vocabulary needs the word space and the period"
        self.symbols = symbols
        self.index = {s: i for i, s in enumerate(symbols)}
        self.space_id = self.index[SPACE]
        self.period_id = self.index["."]
        self.dropped = 0  # symbols outside the vocabulary seen by encode (dropped)

    @classmethod
    def from_symbols(cls, symbols: list[str]) -> "PhonemeTokenizer":
        self = cls.__new__(cls)
        self._init(len(symbols), symbols)
        return self

    def encode_phones(self, phones: str) -> list[int]:
        ids = [self.index[c] for c in phones if c in self.index]
        self.dropped += len(phones) - len(ids)
        return ids

    def encode(self, text: str) -> list[int]:
        """Text -> phoneme ids with sea-g2p (language chosen by `phonemize_text(lang="auto")`)."""
        if isinstance(text, Phonemes):
            return self.encode_phones(text)
        return self.encode_phones(phonemize_text(text))

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.symbols[t] for t in tokens)

    def serialize(self) -> tuple[str, bytes]:
        """(kind, payload) for `encoder_from_serialized`, to cross a process boundary."""
        return "phoneme", json.dumps({"symbols": self.symbols}).encode()

    def __call__(self, text: str) -> torch.Tensor:
        return torch.tensor(self.encode(text))[None, :]


def phoneme_encoder_from_serialized(payload: bytes) -> Callable[[str], list[int]]:
    return PhonemeTokenizer.from_symbols(json.loads(payload.decode())["symbols"]).encode
