"""Speaker embeddings for training DongLao-TTS v2: the precompute tool and the table the loader reads.

    donglaotts speaker-emb --train data/my/train_packed.jsonl --valid data/my/valid_aligned.jsonl \
        --out-train data/my/spk_train --out-valid data/my/spk_valid --encoder weights/v2/pytorch/speaker_encoder

Per manifest row, `--crops` random 3-10 s crops of the utterance are embedded (shorter utterances: the whole clip).
Written next to each other, keyed by the row (line) index of the manifest:
    <out>.emb.npy     float16 [rows, crops, 256]
    <out>.spk.npy     int32   [rows]   speaker id (the row's `speaker` field, else one speaker per audio file)
    <out>.meta.json

A training sample for a row gets the embedding of ANOTHER utterance of the same speaker (random row, random crop), so
the embedding carries timbre and not the text or prosody of the target. A speaker with one utterance falls back to its
own crops. Rows that could not be read are all zeros and never drawn (no valid row = zero embedding, i.e. no speaker).

Resumable: finished chunks are kept in <out>.parts/ until the table is written.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer

logger = logging.getLogger("speaker_emb")
app = typer.Typer(pretty_exceptions_show_locals=False, add_completion=False)

GRID_SEC = 0.5  # crop lengths come from a grid, so equal-length crops share a batch (no padding: it changes the result)
MIN_SEC, MAX_SEC = 3.0, 10.0


class SpeakerTable:
    def __init__(self, prefix: str):
        p = Path(prefix)
        self.emb = np.load(p.with_name(p.name + ".emb.npy"), mmap_mode="r")
        self.spk = np.load(p.with_name(p.name + ".spk.npy"))
        self.crops, self.dim = self.emb.shape[1:]
        assert len(self.emb) == len(self.spk), (self.emb.shape, self.spk.shape)
        order = np.argsort(self.spk, kind="stable")
        bounds = np.flatnonzero(np.diff(self.spk[order])) + 1
        self.by_speaker = {int(self.spk[g[0]]): g for g in np.split(order, bounds) if len(g)}

    def __len__(self) -> int:
        return len(self.spk)

    def _vec(self, row: int, crop: int) -> np.ndarray | None:
        v = np.array(self.emb[row, crop], dtype=np.float32)
        return v if float(np.linalg.norm(v)) > 0.5 else None

    def sample(self, row: int, rng: random.Random) -> torch.Tensor:
        """Embedding [dim] of a random crop of a random other utterance of this row's speaker."""
        rows = self.by_speaker[int(self.spk[row])]
        others = rows[rows != row] if len(rows) > 1 else rows
        for _ in range(4):  # the common case: the first draw is valid
            v = self._vec(int(others[rng.randrange(len(others))]), rng.randrange(self.crops))
            if v is not None:
                return torch.from_numpy(v)
        for r in rng.sample(list(map(int, others)), len(others)):  # rare: scan every candidate
            for c in range(self.crops):
                v = self._vec(r, c)
                if v is not None:
                    return torch.from_numpy(v)
        return torch.zeros(self.dim)


def crop_plan(n_samples: int, sr: int, crops: int, key: str, seed: int) -> list[tuple[int, int]]:
    """(start, length) in samples of each crop, deterministic in (key, seed)."""
    rng = np.random.default_rng(zlib.crc32(f"{key}:{seed}".encode()))
    duration = n_samples / sr
    if duration <= MIN_SEC:
        return [(0, n_samples)] * crops
    grid = np.arange(MIN_SEC, min(MAX_SEC, duration) + 1e-9, GRID_SEC)
    plan = []
    for _ in range(crops):
        n = min(int(round(float(rng.choice(grid)) * sr)), n_samples)
        plan.append((int(rng.integers(0, n_samples - n + 1)), n))
    return plan


@torch.no_grad()
def embed_crops(model, wavs: list[np.ndarray], plans: list[list[tuple[int, int]]], batch: int) -> np.ndarray:
    """[len(wavs), crops, dim] float16. `wavs` are at the encoder's sample rate."""
    out = np.zeros((len(wavs), len(plans[0]), model.emb_dim), np.float16)
    device = next(model.parameters()).device
    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, plan in enumerate(plans):
        for j, (_, n) in enumerate(plan):
            groups[n].append((i, j))
    for n, items in groups.items():
        for a in range(0, len(items), batch):
            chunk = items[a : a + batch]
            x = np.stack([wavs[i][plans[i][j][0] : plans[i][j][0] + n] for i, j in chunk])
            emb = model(torch.from_numpy(x).to(device))["embedding"].float().cpu().numpy()
            for (i, j), v in zip(chunk, emb, strict=True):
                out[i, j] = v
    return out


def build_table(model, manifest: Path, out: Path, crops: int, batch: int, workers: int, seed: int, chunk: int) -> None:
    from donglaotts.training.dataloader.audio import _load_window
    from donglaotts.training.dataloader.manifest import LazyEntries

    entries = LazyEntries(str(manifest), 0, 1)
    sr = model.sample_rate
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)

    def load(line: str) -> tuple[str, np.ndarray | None]:
        d = json.loads(line)
        start = float(d.get("start", 0.0))
        try:
            wav = _load_window(d["path"], start, float(d["duration"]), sr)
        except Exception as exc:  # noqa: BLE001 - the row stays zero and is never drawn
            logger.warning(f"{d['path']}: {exc}")
            wav = None
        return f"{d['path']}@{start}", wav if wav is None or len(wav) >= sr // 2 else None

    speakers: list[str] = []
    with ThreadPoolExecutor(workers) as pool:
        for first in range(0, len(entries), chunk):
            lines = [entries[i] for i in range(first, min(first + chunk, len(entries)))]
            rows = [json.loads(line) for line in lines]
            speakers += [str(d.get("speaker") or d["path"]) for d in rows]
            part = parts / f"{first:010d}.npy"
            if part.exists():
                continue
            loaded = list(pool.map(load, lines))
            good = [i for i, (_, wav) in enumerate(loaded) if wav is not None]
            emb = np.zeros((len(lines), crops, model.emb_dim), np.float16)
            if good:
                wavs = [loaded[i][1] for i in good]
                plans = [crop_plan(len(w), sr, crops, loaded[i][0], seed) for i, w in zip(good, wavs, strict=True)]
                emb[good] = embed_crops(model, wavs, plans, batch)
            tmp = parts / f"{first:010d}.tmp.npy"
            np.save(tmp, emb)
            tmp.rename(part)
            logger.info(f"{manifest.name}: {first + len(lines)}/{len(entries)} rows")

    emb = np.concatenate([np.load(p) for p in sorted(parts.glob("[0-9]" * 10 + ".npy"))])
    assert len(emb) == len(entries), f"{parts} does not match {manifest} (other --chunk or manifest?): delete it"
    ids = {name: i for i, name in enumerate(sorted(set(speakers)))}
    spk = np.array([ids[s] for s in speakers], np.int32)
    np.save(out.with_name(out.name + ".emb.npy"), emb)
    np.save(out.with_name(out.name + ".spk.npy"), spk)
    bad = int((np.linalg.norm(emb.astype(np.float32), axis=-1) < 0.5).all(axis=1).sum())
    single = int((np.bincount(spk) == 1).sum())
    meta = {"manifest": manifest.name, "rows": len(spk), "speakers": len(ids), "crops": crops, "seed": seed,
            "single_utterance_speakers": single, "unreadable_rows": bad}
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(parts)
    logger.info(f"{out}: {meta}")


@app.command()
def main(
    train: Annotated[Path, typer.Option(help="train manifest (train_packed.jsonl)")],
    out_train: Annotated[Path, typer.Option(help="prefix of the train table")],
    valid: Annotated[Path | None, typer.Option(help="validation manifest (valid_aligned.jsonl)")] = None,
    out_valid: Annotated[Path | None, typer.Option(help="prefix of the validation table")] = None,
    encoder: Annotated[Path, typer.Option(help="speaker encoder directory")] = Path("weights/v2/pytorch/speaker_encoder"),
    crops: Annotated[int, typer.Option(help="random crops per utterance")] = 4,
    batch: Annotated[int, typer.Option(help="crops per encoder batch (equal lengths)")] = 32,
    workers: Annotated[int, typer.Option(help="audio reading threads")] = 8,
    seed: Annotated[int, typer.Option()] = 0,
    chunk: Annotated[int, typer.Option(help="rows per resumable chunk")] = 2000,
):
    from donglaottsv2.speaker import load_speaker_encoder

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if (valid is None) != (out_valid is None):
        raise typer.BadParameter("--valid and --out-valid go together")
    model = load_speaker_encoder(encoder, "cuda" if torch.cuda.is_available() else "cpu")
    build_table(model, train, out_train, crops, batch, workers, seed, chunk)
    if valid is not None:
        build_table(model, valid, out_valid, crops, batch, workers, seed, chunk)


if __name__ == "__main__":
    app()
