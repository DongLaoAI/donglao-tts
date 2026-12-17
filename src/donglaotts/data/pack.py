"""Pack an aligned manifest into the training store: codec latents of every utterance + cold-start "stitch" latents.

    donglaotts pack data/aligned.jsonl --out data/my --num-valid 200

Input: jsonl rows {"path": audio file, "transcript": text, "duration": sec, "words": [{"word","start","end"}],
"speaker": optional, "lang": optional "vi"|"en"} -- `donglaotts align` adds `words`. Paths should be absolute.

Output (docs/DATA.md):
  <out>/pack/<unit>.lat.bin     float32 [frames, 64]  full-utterance latents of ~`rows_per_unit` utterances
  <out>/pack/<unit>.stitch.bin  float32 [frames, 64]  cold-start latents of the first `stitch_frames` frames after every
                                word-boundary cut (training cuts an utterance at a random word boundary: the target
                                audio is encoded from a cold start, so those first frames differ from the in-context ones)
  <out>/train_packed.jsonl      manifest (+ train_packed.meta.json: codec hash, latent_dim, stitch_frames)
  <out>/valid_aligned.jsonl     held-out rows, left as audio (validation encodes them with the codec)
Resumable: finished units are skipped. The encoder runs in fp32/TF32 (bf16 changes the latents by 6-16 %).
"""

import gc
import json
import logging
import multiprocessing
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated

import numpy as np
import soundfile as sf
import torch
import typer

from donglaotts.codec import FRAME_SIZE, DongLaoCodec
from donglaotts.training.dataloader.containers import Entry
from donglaotts.training.dataloader.loader import eligible_cuts, latent_cut_frames, latent_target_frames

logger = logging.getLogger("pack")
app = typer.Typer(pretty_exceptions_show_locals=False, add_completion=False)

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
CALIBRATION_MARGIN_FRAMES = 4
_W: dict = {}


def _worker_init(codec_dir: str, compile_: bool):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    codec = DongLaoCodec.from_pretrained(codec_dir, device=dev).eval()
    _W["dev"] = dev
    _W["codec"] = codec
    _W["enc"] = torch.compile(codec.encoder, dynamic=True) if compile_ and dev == "cuda" else codec.encoder


@torch.no_grad()
def _encode(wavs: list[np.ndarray], pad_to: int | None = None, batch_to: int | None = None) -> torch.Tensor:
    """[B, F, 64] float32 cpu latents of zero-padded waveforms (the encoder is causal: right padding never alters
    earlier frames). `batch_to` pads the batch with silent rows so a compiled graph sees a constant batch size."""
    n = max(max(len(w) for w in wavs), pad_to or 0)
    n += (-n) % FRAME_SIZE
    batch = np.zeros((max(len(wavs), batch_to or 0), 1, n), dtype=np.float32)
    for b, w in enumerate(wavs):
        batch[b, 0, : len(w)] = w
    out = _W["enc"](torch.from_numpy(batch).to(_W["dev"]))
    return out.transpose(1, 2).float().cpu()[: len(wavs)]


def _batches(lengths: list[int], budget: int):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur: list[int] = []
    for i in order:
        if cur and lengths[i] * (len(cur) + 1) > budget:
            yield cur
            cur = []
        cur.append(i)
    if cur:
        yield cur


def read_audio(path: str) -> np.ndarray:
    """Mono float32 at 24 kHz."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        import torchaudio.functional as AF

        wav = AF.resample(torch.from_numpy(wav), sr, SAMPLE_RATE).numpy()
    return wav


def measure_stitch_frames(codec: DongLaoCodec, audio: torch.Tensor) -> tuple[int, float]:
    """Frames at the start of a cold encode that differ from the warm (in-context) encode, for THIS encoder."""
    fs = FRAME_SIZE
    full = codec.encode_to_latent(audio)
    k = full.shape[1] // 2
    cold = codec.encode_to_latent(audio[..., k * fs :])
    n = min(cold.shape[1], full.shape[1] - k) - 1
    rel = ((cold[:, :n] - full[:, k : k + n]).norm(dim=-1) / (full[:, k : k + n].norm(dim=-1) + 1e-8)).max(dim=0).values
    prompt_cold = codec.encode_to_latent(audio[..., : k * fs])
    pn = min(prompt_cold.shape[1], k) - 1
    floor = ((prompt_cold[:, :pn] - full[:, :pn]).norm(dim=-1) / (full[:, :pn].norm(dim=-1) + 1e-8)).max().item()
    above = (rel > max(3 * floor, 1e-3)).nonzero()
    frames = int(above.max().item()) + 1 if above.numel() else 0
    return frames + CALIBRATION_MARGIN_FRAMES, floor


def process_unit(job: tuple) -> dict:
    unit_id, rows, out_dir, cfg = job
    pack = Path(out_dir) / "pack"
    marker = pack / f"{unit_id:05d}.done"
    if marker.exists():
        return json.loads((pack / f"{unit_id:05d}.stats.json").read_text())
    t0 = time.time()
    st: Counter = Counter()
    wavs, kept = [], []
    for d in rows:
        try:
            wavs.append(read_audio(d["path"]))
            kept.append(d)
        except Exception as exc:  # noqa: BLE001 -- an unreadable file must not kill the unit
            st["unreadable"] += 1
            logger.warning(f"skip {d['path']}: {exc}")
    budget = int(cfg["encode_budget_sec"] * SAMPLE_RATE)
    lat_parts, lat_off, lat_frames, total = [], {}, {}, 0
    for idx in _batches([len(w) for w in wavs], budget):
        lat = _encode([wavs[i] for i in idx])
        for b, i in enumerate(idx):
            frames = min(max(1, int(len(wavs[i]) * FRAME_RATE / SAMPLE_RATE)), lat.shape[1])
            lat_parts.append(lat[b, :frames].numpy())
            lat_off[i], lat_frames[i] = total, frames
            total += frames
    # `idx` batches are length-sorted, so lat_parts follows that order; offsets above are in that same order.
    jobs = []
    for i, d in enumerate(kept):
        entry = Entry(d["path"], d["duration"], d["transcript"], d["words"])
        cuts = eligible_cuts(entry, cfg["max_voice_prompt_sec"]) or []
        for cf in sorted({latent_cut_frames(c, lat_frames[i], FRAME_RATE) for c, _ in cuts}):
            if cf == 0:
                continue
            tf = latent_target_frames(entry, cf, lat_frames[i], FRAME_RATE, cfg["max_duration"])
            jobs.append((i, cf, min(cfg["stitch_frames"], tf)))
    stitch_parts, stitch_off, s_total = [], {}, 0
    win = cfg["stitch_frames"] * FRAME_SIZE
    per_batch = max(1, int(budget // win))
    for a in range(0, len(jobs), per_batch):
        chunk = jobs[a : a + per_batch]
        windows = [wavs[i][cf * FRAME_SIZE : cf * FRAME_SIZE + n * FRAME_SIZE] for i, cf, n in chunk]
        lat = _encode(windows, pad_to=win, batch_to=per_batch)
        for b, (i, cf, n) in enumerate(chunk):
            stitch_parts.append(lat[b, :n].numpy())
            stitch_off.setdefault(i, {})[str(cf)] = [s_total, n]
            s_total += n

    def dump(parts, name):
        arr = np.concatenate(parts) if parts else np.zeros((0, 64), np.float32)
        tmp = pack / f"{unit_id:05d}.{name}.bin.part"
        arr.astype(np.float32).tofile(tmp)
        tmp.rename(pack / f"{unit_id:05d}.{name}.bin")

    dump(lat_parts, "lat")
    dump(stitch_parts, "stitch")
    lines = []
    for i, d in enumerate(kept):
        row = {k: v for k, v in d.items() if k not in ("lat", "stitch", "pack")}
        # key order matters: the loader's pack-id index looks for '"pack": N, "lat"'
        row.update(pack=unit_id, lat=[lat_off[i], lat_frames[i]], stitch=stitch_off.get(i, {}))
        lines.append(json.dumps(row, ensure_ascii=False))
    (pack / f"{unit_id:05d}.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    st["utterances"] = len(kept)
    st["audio_sec"] = round(sum(len(w) for w in wavs) / SAMPLE_RATE, 1)
    st["stitch_windows"] = len(jobs)
    st["seconds"] = round(time.time() - t0, 1)
    (pack / f"{unit_id:05d}.stats.json").write_text(json.dumps(dict(st)))
    marker.write_text(f"{len(kept)} {len(jobs)}")
    del wavs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(st)


def calibrate(codec_dir: str, rows: list[dict], budget_sec: float) -> tuple[int, float]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    codec = DongLaoCodec.from_pretrained(codec_dir, device=dev).eval()
    pool = sorted((read_audio(d["path"]) for d in rows[:64]), key=len, reverse=True)[:8]
    n = min(len(pool[0]), int(budget_sec * SAMPLE_RATE / len(pool)))
    n -= n % FRAME_SIZE
    audio = torch.zeros(len(pool), 1, n)
    for b, w in enumerate(pool):
        audio[b, 0, : min(len(w), n)] = torch.from_numpy(w[:n])
    frames, floor = measure_stitch_frames(codec, audio.to(dev))
    del codec
    return frames, floor


@app.command()
def main(
    manifest: Annotated[Path, typer.Argument(help="aligned manifest (jsonl with `words`, from `donglaotts align`)")],
    out: Annotated[Path, typer.Option(help="output directory of the packed dataset")],
    codec: Annotated[str, typer.Option(help="codec directory (weights/v1/pytorch/codec)")] = "weights/v1/pytorch/codec",
    num_valid: Annotated[
        int, typer.Option(help="rows held out for validation (random, seeded; by speaker when rows have one)")
    ] = 200,
    rows_per_unit: Annotated[int, typer.Option(help="utterances per pack file")] = 600,
    workers: Annotated[int, typer.Option(help="parallel unit workers sharing the GPU")] = 2,
    encode_budget_sec: Annotated[float, typer.Option(help="audio seconds per encoder batch (GPU memory)")] = 40.0,
    stitch_frames: Annotated[int, typer.Option(help="0 = measure for this encoder (recommended)")] = 0,
    compile: Annotated[bool, typer.Option(help="torch.compile the encoder")] = True,
    max_voice_prompt_sec: float = 5.0,
    max_duration_sec: float = 30.0,
    seed: int = 0,
    limit_units: Annotated[int, typer.Option(help="smoke test: only the first N units (0 = all)")] = 0,
):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = out.resolve()
    (out / "pack").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    for line in manifest.open(encoding="utf-8"):
        d = json.loads(line)
        if not d.get("words") or not d.get("transcript"):
            skipped += 1
            continue
        d["path"] = str(Path(d["path"]).resolve())
        rows.append(d)
    logger.info(f"{len(rows)} aligned rows ({skipped} without words/transcript skipped)")
    # held-out validation rows: whole speakers when the manifest has them, so validation measures unseen voices
    rng = random.Random(seed)
    speakers = sorted({d.get("speaker") for d in rows if d.get("speaker")})
    if speakers and len(speakers) >= 4:
        rng.shuffle(speakers)
        held, per_spk = set(), Counter(d.get("speaker") for d in rows)
        n = 0
        for s in speakers:
            if n >= num_valid:
                break
            held.add(s)
            n += per_spk[s]
        valid = [d for d in rows if d.get("speaker") in held]
        train = [d for d in rows if d.get("speaker") not in held]
    else:
        rng.shuffle(rows)
        valid, train = rows[:num_valid], rows[num_valid:]
    units = [train[i : i + rows_per_unit] for i in range(0, len(train), rows_per_unit)]
    if limit_units:
        units = units[:limit_units]
    logger.info(f"train {sum(map(len, units))} rows in {len(units)} units, valid {len(valid)} rows")
    cal = out / "calibration.json"
    if stitch_frames:
        sf_, floor = stitch_frames, 0.0
    elif cal.exists():
        c = json.loads(cal.read_text())
        sf_, floor = c["stitch_frames"], c["noise_floor"]
    else:
        sf_, floor = calibrate(codec, units[0], encode_budget_sec)
        cal.write_text(json.dumps({"stitch_frames": sf_, "noise_floor": floor}))
        logger.info(f"measured stitch_frames={sf_} (noise floor {floor:.2e})")
    cfg = dict(
        encode_budget_sec=encode_budget_sec,
        stitch_frames=sf_,
        max_voice_prompt_sec=max_voice_prompt_sec,
        max_duration=max_duration_sec,
    )
    jobs = [(i, u, str(out), cfg) for i, u in enumerate(units)]
    tot: Counter = Counter()
    failed: list[int] = []
    t0 = time.time()
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init, initargs=(codec, compile)
    ) as ex:
        futs = {ex.submit(process_unit, j): j[0] for j in jobs}
        for done, fut in enumerate(as_completed(futs), 1):
            try:
                st = fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append(futs[fut])
                logger.error(f"unit {futs[fut]} FAILED: {type(e).__name__}: {str(e)[:300]}")
                continue
            for k, v in st.items():
                if k != "seconds":
                    tot[k] += v
            el = time.time() - t0
            logger.info(
                f"[{done}/{len(jobs)}] {tot['utterances']} utts, {tot['audio_sec'] / 3600:.2f} h | {el / 60:.1f} min, eta {el / done * (len(jobs) - done) / 60:.0f} min"
            )
    if failed:
        raise SystemExit(f"INCOMPLETE: units {failed[:10]} failed; manifests not written. Run again to retry them.")
    with (out / "train_packed.jsonl").open("w", encoding="utf-8") as w:
        for i in range(len(units)):
            w.write((out / "pack" / f"{i:05d}.jsonl").read_text(encoding="utf-8"))
    with (out / "valid_aligned.jsonl").open("w", encoding="utf-8") as w:
        for d in valid:
            w.write(json.dumps(d, ensure_ascii=False) + "\n")
    c = DongLaoCodec.from_pretrained(codec, device="cpu")
    (out / "train_packed.meta.json").write_text(
        json.dumps(
            {
                "pack": True,
                "stitch_frames": sf_,
                "noise_floor": floor,
                "frame_rate": FRAME_RATE,
                "latent_dim": 64,
                "sample_rate": SAMPLE_RATE,
                "codec_encoder_hash": c.encoder_hash(),
            },
            indent=2,
        )
    )
    (out / "stats.json").write_text(json.dumps(dict(tot, units=len(units), valid_rows=len(valid)), indent=1))
    logger.info(f"DONE: {tot['utterances']} utterances, {tot['audio_sec'] / 3600:.2f} h; next: donglaotts phonemize")


if __name__ == "__main__":
    app()
