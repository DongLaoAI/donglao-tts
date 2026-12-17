"""python3 -m donglaotts.onnx --ref ref.wav [--text "..."]... [--out-dir out] [--repeat 3]      timed synthesis
python3 -m donglaotts.onnx --ref ref.wav --stream --text "..."                           streaming: prints first-audio latency
python3 -m donglaotts.onnx --ref ref.wav --long --text "a long paragraph ..."             sentence by sentence (any length)
--voice-cache voice.npy   encode the reference once and reuse it (then the 311 MiB encoder never needs to be loaded)"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from .runtime import OnnxTTS

TEXTS = [
    "xin chào, đây là giọng nói được tạo bởi mô hình student chạy trên cpu.",
    "The quick brown fox jumps over the lazy dog, and then it runs back to the forest.",
    "sáng nay tôi họp online với team marketing, rồi gửi email báo cáo cho khách hàng.",
]


def run_stream(tts, texts, voice, a, out):
    for i, text in enumerate(texts):
        t0 = time.perf_counter()
        pieces, first = [], None
        gen = (
            tts.stream_long(text, voice, seed=a.seed, temp=a.temp, eos_threshold=a.eos_threshold)
            if a.long
            else tts.stream(text, voice, temp=a.temp, eos_threshold=a.eos_threshold, seed=a.seed)
        )
        for y in gen:
            if first is None:
                first = time.perf_counter() - t0
            pieces.append(y)
        wav = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        total, sec = time.perf_counter() - t0, len(wav) / tts.sample_rate
        print(
            f"{text[:40]:<42} first audio {1000 * (first or 0):5.0f} ms | {len(pieces)} pieces | {sec:5.2f}s audio in {total:5.2f}s (RTF {total / max(sec, 1e-9):.3f})"
        )
        if len(wav):
            tts.save(out / f"stream{i}.wav", wav)


def run_timed(tts, texts, voice, a, out):
    tts.synthesize(texts[0], voice, seed=a.seed)  # warm-up
    print(
        f"\n{'text':<34} {'audio':>6} {'frames':>6} {'total':>7} {'RTF':>6} | {'phon':>6} {'frame loop':>10} {'dec wait':>8} | {'ms/frame':>8}"
    )
    tot_a = tot_p = 0.0
    for i, text in enumerate(texts):
        rows = [
            tts.synthesize(text, voice, temp=a.temp, eos_threshold=a.eos_threshold, seed=a.seed + r)
            for r in range(a.repeat)
        ]
        rows = [r for r in rows if len(r[0])]
        if not rows:
            print(f"{text[:32]:<34} nothing generated")
            continue

        def m(k, rows=rows):
            return statistics.median(r[1][k] for r in rows)

        print(
            f"{text[:32]:<34} {m('audio_sec'):6.2f} {m('frames'):6.0f} {m('total_sec'):6.2f}s {m('rtf'):6.3f} | {m('text_sec'):5.3f}s {m('generate_sec'):9.3f}s "
            f"{m('decode_sec'):7.3f}s | {m('ms_per_frame'):8.1f}"
        )
        if not all(r[1]["eos"] for r in rows):
            print("  warning: EOS did not fire (hit the generation cap)")
        tot_a += m("audio_sec")
        tot_p += m("total_sec")
        tts.save(out / f"text{i}.wav", rows[0][0])
    if tot_a:
        print(f"\noverall: {tot_p:.2f}s processing for {tot_a:.2f}s audio -> RTF {tot_p / tot_a:.3f}")


def main():
    ap = argparse.ArgumentParser(prog="donglaotts.onnx")
    ap.add_argument("--model", default="weights/v1/onnx/student")
    ap.add_argument("--ref", help="reference clip (voice prompt: up to 5 s, ended at a pause)")
    ap.add_argument("--voice-cache", help=".npy file: loaded if it exists, otherwise written after encoding --ref")
    ap.add_argument("--text", action="append")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--threads", type=int, default=4, help="decoder/encoder intra-op threads")
    ap.add_argument("--lm-threads", type=int, default=4, help="threads of the per-frame step")
    ap.add_argument("--chunk-frames", type=int, default=4, help="frames per decoded piece when streaming (80 ms each)")
    ap.add_argument(
        "--first-chunk", type=int, default=1, help="frames in the first decoder call (1 = lowest first-audio latency)"
    )
    ap.add_argument(
        "--keep-encoder",
        action="store_true",
        help="keep the voice encoder loaded (+~300 MiB) for many different references",
    )
    ap.add_argument(
        "--no-arena", action="store_true", help="disable the onnxruntime memory arena (slightly different RAM profile)"
    )
    ap.add_argument("--stream", action="store_true", help="stream pieces and report time to first audio")
    ap.add_argument("--long", action="store_true", help="split the text into sentences (implies --stream)")
    ap.add_argument(
        "--repeat", type=int, default=1, help="timed runs per text after one warm-up (seeds seed, seed+1, ...)"
    )
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--eos-threshold", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = time.perf_counter()
    tts = OnnxTTS(
        a.model,
        threads=a.threads,
        lm_threads=a.lm_threads,
        keep_encoder=a.keep_encoder,
        chunk_frames=a.chunk_frames,
        first_chunk=a.first_chunk,
        arena=not a.no_arena,
    )
    print(
        f"model loaded in {time.perf_counter() - t:.2f}s | {a.threads}/{a.lm_threads} threads | fp32 | source {tts.cfg['source']['variant']}"
    )
    cache = Path(a.voice_cache) if a.voice_cache else None
    t = time.perf_counter()
    if cache and cache.exists():
        voice = tts.load_voice(cache)
        print(f"voice loaded from {cache}: {time.perf_counter() - t:.3f}s -> {voice.shape[1]} frames")
    else:
        if not a.ref:
            ap.error("--ref is required unless --voice-cache points to an existing file")
        voice = tts.encode_voice(a.ref)
        print(f"reference encoding (once per voice): {time.perf_counter() - t:.2f}s -> {voice.shape[1]} frames")
        if cache:
            tts.save_voice(cache, voice)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    texts = a.text or TEXTS
    if a.stream or a.long:
        run_stream(tts, texts, voice, a, out)
    else:
        run_timed(tts, texts, voice, a, out)
    print(f"wavs: {out}")


if __name__ == "__main__":
    main()
