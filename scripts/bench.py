#!/usr/bin/env python3
"""Speed of every runtime: latency / real-time factor per sample, and throughput per batch size.

    python scripts/bench.py --weights weights/v1 --voice voice.npy --texts texts.txt \
        [--pytorch cuda,cpu] [--onnx] [--gguf cpp/build-native/dtts_cli] [--batch 1,4,8,16,32] [--threads 4]

RTF = processing time / audio time (lower is faster); xRT = audio time / processing time (higher is faster).
`texts.txt`: one sentence per line (about 5 s of speech each is typical). Results are printed as a table and written to --out (json).
Run it on an otherwise idle machine: the numbers move by +-15% when the CPU/GPU is shared.
"""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path


def sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()


def rss_mib() -> float:
    """Current resident memory of this process (MiB)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return float("nan")


def bench_pytorch(a, texts, device, res):
    import torch

    from donglaotts import DongLaoTTS

    torch.set_num_threads(a.threads)
    tts = DongLaoTTS.from_pretrained(a.weights, variant=a.variant, device=device)
    voice = DongLaoTTS.load_voice(a.voice)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tts.synthesize(texts[0], voice, seed=0)  # warm-up
    rows = []
    for i, t in enumerate(texts[: a.n]):
        sync(device)
        t0 = time.perf_counter()
        out = tts.synthesize(t, voice, seed=i)
        sync(device)
        dt = time.perf_counter() - t0
        rows.append((dt, out.seconds))
    first = []  # time to first audio (TTFA): streaming, first piece after one frame (80 ms of audio)
    for i, t in enumerate(texts[: a.n]):
        sync(device)
        t0 = time.perf_counter()
        next(iter(tts.stream(t, voice, seed=i)))
        sync(device)
        first.append(time.perf_counter() - t0)
    res[f"pytorch-{device}-{a.variant}/single"] = dict(
        latency_ms=1000 * statistics.median(r[0] for r in rows),
        first_audio_ms=1000 * statistics.median(first),
        audio_s=statistics.median(r[1] for r in rows),
        rtf=statistics.median(r[0] / r[1] for r in rows),
        rss_mib=rss_mib(),
        **({"vram_peak_mib": torch.cuda.max_memory_allocated() / 2**20} if device == "cuda" else {}),
    )
    for bs in a.batch:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        batch = (texts * bs)[:bs]
        tts.synthesize_batch(batch, voice, seed=0)  # warm-up for this shape
        reps = []
        for r in range(a.reps):
            sync(device)
            t0 = time.perf_counter()
            outs = tts.synthesize_batch(batch, voice, seed=r)
            sync(device)
            dt = time.perf_counter() - t0
            reps.append((dt, sum(o.seconds for o in outs)))
        dt, audio = (statistics.median(x) for x in zip(*reps))
        res[f"pytorch-{device}-{a.variant}/batch{bs}"] = dict(
            wall_s=dt,
            audio_s=audio,
            xrt=audio / dt,
            per_utt_ms=1000 * dt / bs,
            rtf=dt / audio,
            rss_mib=rss_mib(),
            **({"vram_peak_mib": torch.cuda.max_memory_allocated() / 2**20} if device == "cuda" else {}),
        )


def bench_onnx(a, texts, res):
    from donglaotts.onnx import OnnxTTS

    tts = OnnxTTS(str(Path(a.weights) / "onnx" / "student"), threads=a.threads, lm_threads=a.threads)
    voice = tts.load_voice(a.voice)
    tts.synthesize(texts[0], voice, seed=0)
    rows, first = [], []
    for i, t in enumerate(texts[: a.n]):
        t0 = time.perf_counter()
        wav, info = tts.synthesize(t, voice, seed=i)
        rows.append((time.perf_counter() - t0, len(wav) / tts.sample_rate))
        t0 = time.perf_counter()
        next(iter(tts.stream(t, voice, seed=i)))
        first.append(time.perf_counter() - t0)
    res["onnx-cpu/single"] = dict(
        latency_ms=1000 * statistics.median(r[0] for r in rows),
        audio_s=statistics.median(r[1] for r in rows),
        rtf=statistics.median(r[0] / r[1] for r in rows),
        first_audio_ms=1000 * statistics.median(first),
    )
    if (Path(a.weights) / "onnx" / "student" / "lm_batch.onnx").exists():
        for bs in a.batch:
            batch = (texts * bs)[:bs]
            tts.synthesize_batch(batch, voice, seed=0)  # warm-up (also loads the batch graph)
            reps = []
            for r in range(a.reps):
                t0 = time.perf_counter()
                outs = tts.synthesize_batch(batch, voice, seed=r)
                reps.append((time.perf_counter() - t0, sum(len(w) for w, _ in outs) / tts.sample_rate))
            dt, audio = (statistics.median(x) for x in zip(*reps))
            res[f"onnx-cpu/batch{bs}"] = dict(
                wall_s=dt, audio_s=audio, xrt=audio / dt, per_utt_ms=1000 * dt / bs, rtf=dt / audio, rss_mib=rss_mib()
            )


def _rows(out: str) -> list[dict]:
    rows = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    return [r for r in rows if "total_ms" in r]


def bench_gguf(a, texts, res):
    from donglaotts.onnx.frontend import PhonemeFrontend

    fe = PhonemeFrontend(Path(a.weights) / "pytorch" / "phonemes.json")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lines = work / "bench.lines"
    lines.write_text(
        "".join(f"{fe.phonemize(fe.prepare(t))}\t{i}\n" for i, t in enumerate(texts[: a.n])), encoding="utf-8"
    )
    for prec in ("f32", "f16", "q8_0"):
        model = Path(a.weights) / "gguf" / "student" / f"student-{prec}.gguf"
        if not model.exists():
            continue
        cmd = [
            a.gguf,
            "--model",
            str(model),
            "--voice",
            a.voice,
            "--phonemes-file",
            str(lines),
            "--json",
            "--threads",
            str(a.threads),
        ]
        rows = _rows(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        res[f"gguf-{prec}/single"] = dict(
            latency_ms=statistics.median(r["total_ms"] for r in rows),
            audio_s=statistics.median(r["audio_sec"] for r in rows),
            rtf=statistics.median(r["rtf"] for r in rows),
            first_audio_ms=statistics.median(r["first_audio_ms"] for r in rows),
        )
        # no in-process batching: throughput = P independent processes, `threads` threads each
        for p in a.procs:
            t0 = time.perf_counter()
            ps = [
                subprocess.Popen(cmd[:-1] + [str(max(1, a.threads // p))], stdout=subprocess.PIPE, text=True)
                for _ in range(p)
            ]
            audio = 0.0
            for q in ps:
                audio += sum(r["audio_sec"] for r in _rows(q.communicate()[0]))
            dt = time.perf_counter() - t0
            res[f"gguf-{prec}/procs{p}"] = dict(wall_s=dt, audio_s=audio, xrt=audio / dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/v1")
    ap.add_argument("--voice", required=True, help="voice.npy [frames, 64]")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--n", type=int, default=20, help="sentences for the per-sample numbers")
    ap.add_argument("--pytorch", default="", help="comma list of devices: cuda,cpu")
    ap.add_argument("--variant", default="student", help="PyTorch model: student or teacher")
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--gguf", default=None, help="path of dtts_cli")
    ap.add_argument("--batch", type=lambda s: [int(x) for x in s.split(",")], default=[1, 4, 8, 16, 32])
    ap.add_argument("--procs", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 4])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--work", default="/tmp/dtts_bench")
    ap.add_argument("--out", default="bench.json")
    a = ap.parse_args()
    texts = [t.strip() for t in Path(a.texts).read_text(encoding="utf-8").splitlines() if t.strip()]
    res: dict = {}
    for dev in filter(None, a.pytorch.split(",")):
        bench_pytorch(a, texts, dev, res)
    if a.onnx:
        bench_onnx(a, texts, res)
    if a.gguf:
        bench_gguf(a, texts, res)
    for k, v in res.items():
        print(f"{k:24}", {kk: round(vv, 3) for kk, vv in v.items()})
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
