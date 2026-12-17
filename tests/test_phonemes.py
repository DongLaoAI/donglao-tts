"""Phoneme input: tokenizer, the precomputed tables (scripts/phonemize_manifest.py) and the loader slice. Needs sea-g2p."""

import json
import multiprocessing as mp
import random

import pytest

pytest.importorskip("sea_g2p")

from donglaotts.data import phonemize as pm  # noqa: E402
from donglaotts.phoneme import PhonemeTokenizer, has_vietnamese, phonemize_text, read_rows  # noqa: E402
from donglaotts.training.dataloader.containers import Entry  # noqa: E402
from donglaotts.training.dataloader.loader import DataLoader  # noqa: E402
from donglaotts.training.dataloader.phone_table import PhoneTable  # noqa: E402

VI = [
    "xin chào, đây là giọng nói đang được huấn luyện.",
    "sáng nay tôi họp online với team marketing, rồi gửi email.",
    "hôm nay trời nắng đẹp?",
]
EN = [
    "The quick brown fox jumps over the lazy dog.",
    'I will give you a rare treat, "said" Tom.',
    "Do you know - a well-known man?",
]


def _write_manifest(path, n=24):
    rng = random.Random(0)
    lines = []
    for i in range(n):
        text = rng.choice(EN) if i % 3 == 0 else rng.choice(VI)
        words = [{"word": w, "start": 0.1 * k, "end": 0.1 * k + 0.05} for k, w in enumerate(text.split())]
        lines.append(
            json.dumps(
                {
                    "path": f"r{i}",
                    "duration": 3.0,
                    "transcript": text,
                    "words": words,
                    "lang": ("en" if i % 3 == 0 else "vi"),
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(lines) + "\n")


def test_language_rules():
    assert has_vietnamese("họp") and not has_vietnamese("the quick brown fox")
    # a whole Vietnamese sentence decides per word; English input is read word by word
    assert "ɑːnlaɪn" in phonemize_text("sáng nay tôi họp online").replace("ˈ", "")
    assert phonemize_text("do you know") == " ".join(read_rows([["do", "you", "know"]], ["en"])[0][0])


def test_tokenizer_roundtrip(tmp_path):
    text = "xin chào, the fox."
    ph = phonemize_text(text)
    tok = PhonemeTokenizer.from_symbols([" ", ".", ","] + sorted(set(ph) - set(" .,")))
    ids = tok.encode(text)
    assert tok.decode(ids) == ph and tok.dropped == 0
    kind, payload = tok.serialize()
    from donglaotts.phoneme import phoneme_encoder_from_serialized

    assert kind == "phoneme" and phoneme_encoder_from_serialized(payload)(text) == ids


def test_tables_equal_live_reading_and_loader_slice(tmp_path):
    man = tmp_path / "m.jsonl"
    _write_manifest(man)
    ctx = mp.get_context("spawn")
    vocab = tmp_path / "vocab.json"
    symbols = pm.build_vocab(ctx, str(man), str(man), 100, 2, vocab)
    out = str(tmp_path / "ph")
    pm.phonemize(ctx, str(man), out, symbols, 2, 5, False)
    pm.check(str(man), out, symbols, 100)
    table = PhoneTable(out)
    meta = json.loads(open(out + ".meta.json").read())
    assert meta["rows"] == 24 and meta["unknown_symbols"] == 0 and meta["rows_en"] == 8

    # the slice after a cut at word w0 == the live reading of those words (word 0 .. end, spaces between words)
    line = json.loads(man.read_text().splitlines()[1])
    words = [w["word"] for w in line["words"]]
    readings = read_rows([words], ["vi"])[0][0]
    index = {s: i for i, s in enumerate(symbols)}
    for w0 in range(len(words)):
        live = " ".join(r for r in readings[w0:] if r)
        assert table.suffix(1, w0).tolist() == [index[c] for c in live]

    # DataLoader._text_tokens: the table slice, final period dropped with probability 1 (and only a final period)
    loader = DataLoader.__new__(DataLoader)
    loader.phones, loader.rng, loader.final_punct_dropout = table, random.Random(0), 1.0
    entry = Entry("r1", 3.0, line["transcript"], line["words"], row=1)
    ids = loader._text_tokens(entry, "", 0).tolist()
    full = table.suffix(1, 0).tolist()
    assert ids == (full[:-1] if full[-1] == index["."] else full)
    q = Entry("r2", 3.0, "x", json.loads(man.read_text().splitlines()[2])["words"], row=2)
    loader.final_punct_dropout = 0.0
    assert loader._text_tokens(q, "", 0).tolist() == table.suffix(2, 0).tolist()
