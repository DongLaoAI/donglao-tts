"""Precomputed phoneme ids of a manifest (written by training/scripts/phonemize_manifest.py).

Three arrays next to each other, memory-mapped and shared by every loader process:
  <prefix>.phone_ids.npy   uint8  all phoneme ids, row after row, word after word; a word's ids end with the word space
  <prefix>.word_off.npy    uint32 [words + 1] start of each word in phone_ids
  <prefix>.row_word.npy    uint32 [rows + 1] first word slot of each manifest row (global line index)
  <prefix>.meta.json       space/period ids, row/word counts, the manifest it was built from
The words of a row are the row's `words` list (the same indices the loader draws cuts from), so the text after a cut at word i
is ONE contiguous slice: phone_ids[word_off[w0 + i] : word_off[w0 + n_words]].
"""

import json
from pathlib import Path

import numpy as np


class PhoneTable:
    def __init__(self, prefix: str):
        self.prefix = prefix
        self.meta = json.loads(Path(prefix + ".meta.json").read_text())
        self.ids = np.load(prefix + ".phone_ids.npy", mmap_mode="r")
        self.word_off = np.load(prefix + ".word_off.npy", mmap_mode="r")
        self.row_word = np.load(prefix + ".row_word.npy", mmap_mode="r")
        self.space_id = int(self.meta["space_id"])
        self.period_id = int(self.meta["period_id"])
        self.rows = len(self.row_word) - 1
        assert self.rows == int(self.meta["rows"]), f"{prefix}: corrupt row table"

    def n_words(self, row: int) -> int:
        return int(self.row_word[row + 1]) - int(self.row_word[row])

    def suffix(self, row: int, first_word: int) -> np.ndarray:
        """Phoneme ids of words first_word.. of manifest line `row`, word spaces between the words, none at the end."""
        a, b = int(self.row_word[row]), int(self.row_word[row + 1])
        ids = self.ids[int(self.word_off[a + first_word]) : int(self.word_off[b])]
        if len(ids) and ids[-1] == self.space_id:
            ids = ids[:-1]
        return np.asarray(ids, dtype=np.int64)
