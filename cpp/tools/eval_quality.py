#!/usr/bin/env python3
"""Quality of each GGUF precision (and the ONNX runtime) on the same sentences: WER (Whisper) + UTMOS + duration sanity.

    python3 tools/eval_quality.py --work /tmp/ev --en en.txt --vi vi.txt --voice voice.npy \
        --gguf f32=m-f32.gguf --gguf f16=m-f16.gguf --gguf q8_0=m-q8_0.gguf --onnx weights/v1/onnx/student

One sentence per line in --en / --vi. Every GGUF configuration uses the same per-sentence seeds, so differences between them are
paired (same noise); ONNX uses numpy's RNG: an independent sample of the same distribution. Needs: donglaotts[onnx], transformers, sea-g2p,
a built cpp/build-native/dtts_cli; UTMOS is fetched with torch.hub (tarepan/SpeechMOS) and skipped when unavailable.
"""

import argparse
import json
import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def norm(t, lang):
    t = unicodedata.normalize("NFC", t.lower())
    t = re.sub(r"[^\w\s']", " ", t) if lang == "en" else re.sub(r"[^\w\s]", " ", t)
    return t.replace("_", " ").split()


def edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


_ASR = {}


def asr(wavs, lang, model_id, device):
    import scipy.signal as ss
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if model_id not in _ASR:
        _ASR[model_id] = (
            WhisperProcessor.from_pretrained(model_id),
            WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval(),
        )
    proc, model = _ASR[model_id]
    out = []
    for i in range(0, len(wavs), 8):
        batch = []
        for p in wavs[i : i + 8]:
            w, sr = sf.read(p, dtype="float32")
            batch.append(ss.resample_poly(w, 16000, sr).astype(np.float32) if sr != 16000 else w)
        feats = proc(batch, sampling_rate=16000, return_tensors="pt").input_features.to(device, torch.float16)
        with torch.no_grad():
            ids = model.generate(
                feats, language=lang, task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200
            )
        out += proc.batch_decode(ids, skip_special_tokens=True)
    return [o.strip() for o in out]


def utmos(wavs, device):
    import scipy.signal as ss
    import torch

    try:
        m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
    except Exception as e:  # noqa: BLE001
        print("UTMOS unavailable:", str(e)[:100])
        return [float("nan")] * len(wavs)
    r = []
    for p in wavs:
        w, sr = sf.read(p, dtype="float32")
        w = ss.resample_poly(w, 16000, sr).astype(np.float32) if sr != 16000 else w
        with torch.no_grad():
            r.append(float(m(torch.from_numpy(w)[None].to(device), 16000).item()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--en", required=True, help="text file, one English sentence per line")
    ap.add_argument("--vi", required=True, help="text file, one Vietnamese sentence per line")
    ap.add_argument("--n", type=int, default=100, help="sentences per language")
    ap.add_argument("--voice", required=True, help="voice.npy [frames, 64]")
    ap.add_argument("--gguf", action="append", default=[], metavar="NAME=FILE[:extra dtts_cli args]")
    ap.add_argument("--onnx", default=None, help="ONNX student directory (baseline)")
    ap.add_argument("--cli", default=str(ROOT / "build-native" / "dtts_cli"))
    ap.add_argument("--vocab", default=str(ROOT.parent / "weights" / "v1" / "pytorch" / "phonemes.json"))
    ap.add_argument("--asr", default="openai/whisper-large-v3")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    from donglaotts.onnx.frontend import PhonemeFrontend

    fe = PhonemeFrontend(a.vocab)
    sets = {
        lang: [t.strip() for t in Path(f).read_text(encoding="utf-8").splitlines() if t.strip()][: a.n]
        for lang, f in (("en", a.en), ("vi", a.vi))
    }
    for lang, texts in sets.items():
        (work / f"{lang}.lines").write_text(
            "".join(f"{fe.phonemize(fe.prepare(t))}\t{1000 * (lang == 'vi') + i}\n" for i, t in enumerate(texts)),
            encoding="utf-8",
        )
    runs = {}
    for c in a.gguf:
        name, rest = c.split("=", 1)
        model, *extra = rest.split(":", 1)
        for lang in sets:
            d = work / name / lang
            d.mkdir(parents=True, exist_ok=True)
            cmd = [
                a.cli,
                "--model",
                model,
                "--voice",
                a.voice,
                "--phonemes-file",
                str(work / f"{lang}.lines"),
                "--out-dir",
                str(d),
            ]
            subprocess.run(cmd + (extra[0].split() if extra else []), check=True, stdout=subprocess.DEVNULL)
        runs[name] = work / name
    if a.onnx:
        from donglaotts.onnx import OnnxTTS

        tts = OnnxTTS(a.onnx)
        v = tts.load_voice(a.voice)
        for lang, texts in sets.items():
            d = work / "onnx" / lang
            d.mkdir(parents=True, exist_ok=True)
            for i, t in enumerate(texts):
                wav, _ = tts.synthesize(t, v, seed=1000 * (lang == "vi") + i)
                sf.write(d / f"utt{i:04d}.wav", wav, tts.sample_rate)
        runs["onnx"] = work / "onnx"
    res = {}
    for name, d in runs.items():
        for lang, texts in sets.items():
            wavs = [str(d / lang / f"utt{i:04d}.wav") for i in range(len(texts))]
            hyp = asr(wavs, lang, a.asr, a.device)
            errs = words = 0
            per = []
            for t, h in zip(texts, hyp, strict=True):
                r, hh = norm(t, lang), norm(h, lang)
                e = edit(r, hh)
                errs += e
                words += len(r)
                per.append(e / max(1, len(r)))
            dur = [sf.info(p).duration for p in wavs]
            mos = utmos(wavs, a.device)
            res[f"{name}/{lang}"] = dict(
                wer=100 * errs / words,
                utmos=float(np.nanmean(mos)),
                dur_mean=float(np.mean(dur)),
                bad_utts=int(sum(p > 0.5 for p in per)),
                n=len(texts),
                per_utt_wer=per,
                utmos_per_utt=mos,
            )
            r = res[f"{name}/{lang}"]
            print(
                f"{name:>8}/{lang}: WER {r['wer']:5.2f}  UTMOS {r['utmos']:.3f}  dur {r['dur_mean']:.2f}s  utts WER>50%: {r['bad_utts']}",
                flush=True,
            )
    (work / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
