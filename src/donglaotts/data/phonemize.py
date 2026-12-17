"""Precompute the phoneme ids of a manifest with sea-g2p (the input of a `tokenizer: phoneme` run).

    donglaotts phonemize --train data/my/train_packed.jsonl --valid data/my/valid_aligned.jsonl \
        --out-train data/my/phones_train --out-valid data/my/phones_valid --vocab weights/v1/pytorch/phonemes.json

Per manifest row the words of its `words` list are read (see donglaotts/phoneme.py for the rules: Vietnamese rows as whole
sentences, English rows word by word) and written as flat uint8 ids; the loader then takes the text after a cut as one slice
(training/dataloader/phone_table.py has the format). `--vocab` is built from a sample of the train rows plus every valid row when
the file does not exist yet, and reused as it is otherwise. The language of a row is its `lang` field ("vi" / "en"), else Vietnamese when the transcript has a Vietnamese letter.

Safe to re-run: outputs are written to temporary names and renamed at the end; existing outputs are refused unless --force.
"""

import collections
import hashlib
import json
import logging
import multiprocessing as mp
import os
import random
import time
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from donglaotts.training.dataloader.manifest import LazyEntries

logger = logging.getLogger("phonemize_manifest")
app = typer.Typer(pretty_exceptions_show_locals=False)

_W: dict = {}


def row_lang(d: dict) -> str:
    """ "vi" or "en": the row's `lang` field, else Vietnamese when its transcript has a Vietnamese letter."""
    from donglaotts.phoneme import has_vietnamese

    return d.get("lang") or ("vi" if has_vietnamese(d["transcript"]) else "en")


def _init_worker(symbols: list[str] | None, path: str) -> None:
    os.environ.setdefault("RAYON_NUM_THREADS", "2")  # one Rust thread pool per worker: do not oversubscribe the cores
    _W["index"] = {s: i for i, s in enumerate(symbols)} if symbols else None
    _W["fd"] = os.open(path, os.O_RDONLY)
    _W["off"] = np.fromfile(path + ".idx", dtype=np.uint64)


def _rows_of(lines: list[bytes]) -> tuple[list[list[str]], list[str]]:
    rows, langs = [], []
    for line in lines:
        d = json.loads(line)
        words = [w["word"] for w in d["words"]] if d.get("words") else d["transcript"].split()
        rows.append(words)
        langs.append(row_lang(d))
    return rows, langs


def _read_lines(a: int, b: int) -> list[bytes]:
    off = _W["off"]
    return os.pread(_W["fd"], int(off[b] - off[a]), int(off[a])).splitlines()


def _count_symbols(rows_idx: list[int]) -> collections.Counter:
    """Characters of the readings of the given rows (for the vocabulary)."""
    from donglaotts.phoneme import read_rows

    off = _W["off"]
    lines = [os.pread(_W["fd"], int(off[i + 1] - off[i]), int(off[i])) for i in rows_idx]
    rows, langs = _rows_of(lines)
    out = collections.Counter()
    for r in read_rows(rows, langs)[0]:
        out.update("".join(r))
    return out


def _encode_chunk(span: tuple[int, int]):
    from donglaotts.phoneme import SPACE, read_rows

    a, b = span
    rows, langs = _rows_of(_read_lines(a, b))
    readings, fallback = read_rows(rows, langs)
    index, space = _W["index"], _W["index"][SPACE]
    n_words, word_len, ids, unknown, silent = [], [], bytearray(), 0, 0
    for words in readings:
        n_words.append(len(words))
        for r in words:
            if not r:
                word_len.append(0)
                silent += 1
                continue
            w = [index[c] for c in r if c in index]
            unknown += len(r) - len(w)
            w.append(space)
            assert len(w) < 256, "a word with more than 254 phoneme symbols"
            word_len.append(len(w))
            ids += bytes(w)
    return (
        np.asarray(n_words, np.uint16),
        np.asarray(word_len, np.uint8),
        bytes(ids),
        {"fallback": fallback, "unknown": unknown, "silent": silent, "en": langs.count("en"), "vi": langs.count("vi")},
    )


def _spans(n: int, chunk: int) -> list[tuple[int, int]]:
    return [(a, min(a + chunk, n)) for a in range(0, n, chunk)]


def build_vocab(ctx, train: str, valid: str, sample: int, workers: int, vocab_path: Path) -> list[str]:
    counts = collections.Counter()
    for path, n_rows in ((train, sample), (valid, None)):
        LazyEntries(path, 0, 1)  # builds <path>.idx when missing
        n_lines = os.path.getsize(path + ".idx") // 8 - 1
        picks = (
            sorted(random.Random(0).sample(range(n_lines), min(n_rows, n_lines))) if n_rows else list(range(n_lines))
        )
        parts = [picks[i : i + 2000] for i in range(0, len(picks), 2000)]
        with ctx.Pool(workers, _init_worker, (None, path)) as pool:
            for c in pool.imap_unordered(_count_symbols, parts):
                counts.update(c)
    symbols = [" "] + sorted(c for c in counts if c != " " and not c.isspace())
    assert "." in symbols, "no '.' in the readings: is sea-g2p working?"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(
        json.dumps({"symbols": symbols, "counts": {c: counts[c] for c in symbols}}, ensure_ascii=False, indent=1)
    )
    logger.info(f"vocabulary: {len(symbols)} symbols -> {vocab_path}")
    return symbols


def phonemize(ctx, manifest: str, out: str, symbols: list[str], workers: int, chunk_rows: int, force: bool) -> None:
    from donglaotts.phoneme import SPACE

    names = ("phone_ids.npy", "word_off.npy", "row_word.npy", "meta.json")
    if not force and any(Path(f"{out}.{n}").exists() for n in names):
        raise SystemExit(f"{out}.* exists: pass --force to rebuild")
    LazyEntries(manifest, 0, 1)  # builds <manifest>.idx once, here
    n_lines = os.path.getsize(manifest + ".idx") // 8 - 1
    t0 = time.time()
    all_n, all_len, ids, stats = [], [], [], collections.Counter()
    with ctx.Pool(workers, _init_worker, (symbols, manifest)) as pool:
        for k, (n_words, word_len, chunk_ids, st) in enumerate(pool.imap(_encode_chunk, _spans(n_lines, chunk_rows))):
            all_n.append(n_words)
            all_len.append(word_len)
            ids.append(chunk_ids)
            stats.update(st)
            if k % 50 == 0:
                logger.info(f"{Path(manifest).name}: {sum(map(len, all_n))}/{n_lines} rows, {time.time() - t0:.0f}s")
    n_words, word_len = np.concatenate(all_n), np.concatenate(all_len)
    flat = np.frombuffer(b"".join(ids), dtype=np.uint8)
    assert len(n_words) == n_lines and int(word_len.sum()) == len(flat)
    assert len(flat) < 2**32 and len(word_len) < 2**32, "tables need 64-bit offsets"
    word_off = np.zeros(len(word_len) + 1, np.uint32)
    word_off[1:] = np.cumsum(word_len, dtype=np.uint64)
    row_word = np.zeros(n_lines + 1, np.uint32)
    row_word[1:] = np.cumsum(n_words, dtype=np.uint64)
    total_symbols = max(1, len(flat) - int((word_len > 0).sum()))
    meta = {
        "rows": int(n_lines),
        "words": int(len(word_len)),
        "ids": int(len(flat)),
        "space_id": symbols.index(SPACE),
        "period_id": symbols.index("."),
        "vocab_sha1": hashlib.sha1("".join(symbols).encode()).hexdigest()[:12],
        "vocab_size": len(symbols),
        "manifest": Path(manifest).name,
        "manifest_bytes": os.path.getsize(manifest),
        "rows_en": stats["en"],
        "rows_vi": stats["vi"],
        "vi_rows_word_by_word": stats["fallback"],
        "silent_words": stats["silent"],
        "unknown_symbols": stats["unknown"],
        "unknown_share": stats["unknown"] / total_symbols,
        "ids_per_row": len(flat) / n_lines,
        "seconds": round(time.time() - t0, 1),
    }
    try:
        from importlib.metadata import version

        meta["sea_g2p"] = version("sea-g2p")
    except Exception:  # noqa: BLE001
        pass
    if meta["unknown_share"] > 1e-5:
        raise SystemExit(
            f"{stats['unknown']} symbols outside the vocabulary ({meta['unknown_share']:.2e} of all): rebuild the vocabulary"
        )
    for name, arr in (("phone_ids.npy", flat), ("word_off.npy", word_off), ("row_word.npy", row_word)):
        np.save(f"{out}.{name}.tmp.npy", arr)
        os.replace(f"{out}.{name}.tmp.npy", f"{out}.{name}")
    Path(f"{out}.meta.json.tmp").write_text(json.dumps(meta, indent=1))
    os.replace(f"{out}.meta.json.tmp", f"{out}.meta.json")
    logger.info(f"{out}: {json.dumps(meta)}")


def check(manifest: str, out: str, symbols: list[str], n: int) -> None:
    """Recompute `n` random rows live and compare with the table at word 0 and at a random word."""
    from donglaotts.phoneme import read_rows
    from donglaotts.training.dataloader.phone_table import PhoneTable

    table, index = PhoneTable(out), {s: i for i, s in enumerate(symbols)}
    entries = LazyEntries(manifest, 0, 1)
    rng = random.Random(1)
    bad = 0
    for row in rng.sample(range(table.rows), min(n, table.rows)):
        d = json.loads(entries[row])
        words = [w["word"] for w in d["words"]] if d.get("words") else d["transcript"].split()
        lang = row_lang(d)
        readings = read_rows([words], [lang])[0][0]
        assert table.n_words(row) == len(words), (row, table.n_words(row), len(words))
        for w0 in (0, rng.randrange(len(words))):
            live = " ".join(r for r in readings[w0:] if r)
            want = [index[c] for c in live if c in index]
            got = table.suffix(row, w0).tolist()
            bad += want != got
    if bad:
        raise SystemExit(f"{out}: {bad} slices differ from the live reading")
    logger.info(f"{out}: {2 * min(n, table.rows)} random slices equal the live sea-g2p reading")


@app.command()
def main(
    train: Annotated[Path, typer.Option(help="train manifest (jsonl with `words`)")],
    out_train: Annotated[str, typer.Option(help="output prefix of the train tables")],
    valid: Annotated[Path, typer.Option(help="valid manifest")],
    out_valid: Annotated[str, typer.Option(help="output prefix of the valid tables")],
    vocab: Annotated[Path, typer.Option(help="phoneme vocabulary json: built if missing, reused otherwise")] = Path(
        "weights/v1/pytorch/phonemes.json"
    ),
    workers: int = 24,
    chunk_rows: int = 4000,
    vocab_sample: Annotated[int, typer.Option(help="train rows read for the vocabulary")] = 300_000,
    check_rows: int = 2000,
    force: bool = False,
):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ctx = mp.get_context("spawn")  # sea-g2p's Rust thread pool must not be forked
    for m in (train, valid):
        LazyEntries(str(m), 0, 1)
    if vocab.exists():
        symbols = json.loads(vocab.read_text())["symbols"]
        logger.info(f"vocabulary {vocab}: {len(symbols)} symbols (reused)")
    else:
        symbols = build_vocab(ctx, str(train), str(valid), vocab_sample, workers, vocab)
    for m, o in ((valid, out_valid), (train, out_train)):
        phonemize(ctx, str(m), o, symbols, workers, chunk_rows, force)
        check(str(m), o, symbols, check_rows)
    logger.info(
        f"set lookup_table: n_bins {len(symbols)}, tokenizer phoneme, tokenizer_path {vocab}; data.phones {out_train}, data.valid_phones {out_valid}"
    )


if __name__ == "__main__":
    app()
