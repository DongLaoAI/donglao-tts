#!/usr/bin/env python3
"""Build the audio samples of the model cards: reference voice (from the TRAINING sets) -> cloned speech.

    python scripts/make_samples.py --weights weights/v1 --out hf/samples [--device cuda]

Three categories, one voice and one sentence each: vi (Vietnamese), en (English), mix (Vietnamese + English code-switching).
For every category: take candidate reference clips from a training shard, keep the cleanest (UTMOS), synthesise a few
new sentences with each, score the clones (Whisper WER, UTMOS, speaker similarity with ReDimNet2) and keep the best
voices. Writes `<out>/<cat>/ref_N.wav` (the prompt the model hears: up to 5 s, ended at a pause), `<cat>/gen_N_M.wav` and `samples.json`.
The sentences are written for this script, not taken from the training sets.
Sources (train splits): DongLaoAudio-Vi-5000h (vi), hifitts2 (en), DongLaoAudio-Vi-En-2000h (mix); paths below.
"""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf
import torch

from donglaotts.prompt import trim_prompt

DATA = Path(os.environ.get("DONGLAOTTS_DATA", "data/tts_dataset"))  # test set used for the published samples
SHARDS = {
    "vi": DATA / "DongLaoAudio-Vi-5000h/data/part01/train-00000-of-00131.parquet",
    "en": DATA / "hifitts2_2000h/train-00000.parquet",
    "mix": DATA / "DongLaoAudio-Vi-En-2000h/data/part01/train-00000-of-00097.parquet",
}
TEXTS = {
    "vi": [
        "Ngân hàng đã gửi mã xác thực đến số điện thoại của quý khách, vui lòng không chia sẻ mã này cho bất kỳ ai.",
        "Hôm nay trời Sài Gòn nắng đẹp, chúng tôi sẽ cùng nhau đi dạo dọc bờ sông và thưởng thức một ly cà phê sữa đá.",
        "Bệnh viện tiếp nhận bệnh nhân từ bảy giờ sáng đến bốn giờ chiều, từ thứ hai đến thứ sáu hàng tuần.",
    ],
    "en": [
        "The quarterly report shows steady growth, and the team is confident about the next product launch.",
        "Please remember to bring your passport and boarding pass to the airport at least two hours before departure.",
        "She opened the window, and the smell of fresh rain filled the quiet little room.",
    ],
    "mix": [
        "Chào các bạn, hôm nay mình sẽ hướng dẫn cách đăng ký tài khoản, first you need to download the app from the store.",
        "Đơn hàng của anh đã được giao thành công, thank you for shopping with us and see you again soon.",
        "Cuộc họp bắt đầu lúc chín giờ sáng, please send me the slides before the meeting so we can review them together.",
    ],
}
LANG = {"vi": "vi", "en": "en", "mix": None}
SR = 24000


def to24k(wav: np.ndarray, sr: int) -> np.ndarray:
    return ss.resample_poly(wav, SR, sr).astype(np.float32) if sr != SR else wav.astype(np.float32)


def candidates(cat: str, n_rows: int):
    """Reference clips (up to 5 s, ended at a pause) of one-per-speaker rows of a training shard."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(SHARDS[cat])
    seen, out = set(), []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g).to_pylist()
        for r in t:
            spk = str(r.get("speaker_id", r.get("speaker")))
            if spk in seen:
                continue
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            wav = to24k(wav.mean(1), sr)
            if len(wav) < 5.5 * SR:  # a full 5 s prompt plus some margin
                continue
            seen.add(spk)
            out.append(
                dict(speaker=spk, gender=r.get("gender", "unknown"), wav=trim_prompt(wav[: 8 * SR], SR))
            )  # what the model hears: ended at a pause
        if len(out) >= n_rows:
            break
    return out


class Scorers:
    def __init__(self, device):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
        self.sv = (
            torch.hub.load(
                "PalabraAI/redimnet2",
                "redimnet2",
                model_name="b6",
                train_type="lm",
                dataset="vb2+vox2_v0",
                trust_repo=True,
                skip_validation=True,
            )
            .to(device)
            .eval()
        )
        self.proc = WhisperProcessor.from_pretrained("openai/whisper-large-v3")
        self.asr = (
            WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3", torch_dtype=torch.float16)
            .to(device)
            .eval()
        )

    def mos(self, wav24):
        w = torch.from_numpy(ss.resample_poly(wav24, 2, 3).astype(np.float32))[None].to(self.device)
        with torch.no_grad():
            return float(self.utmos(w, 16000).item())

    def emb(self, wav24):
        w = torch.from_numpy(ss.resample_poly(wav24, 2, 3).astype(np.float32))[None].to(self.device)
        with torch.no_grad():
            return torch.nn.functional.normalize(self.sv(w), dim=-1)[0]

    def sim(self, a, b):
        return float((self.emb(a) * self.emb(b)).sum())

    def transcribe(self, wav24, lang):
        w = ss.resample_poly(wav24, 2, 3).astype(np.float32)
        f = self.proc(w, sampling_rate=16000, return_tensors="pt").input_features.to(self.device, torch.float16)
        with torch.no_grad():
            ids = self.asr.generate(
                f, language=lang, task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200
            )
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def wer(ref: str, hyp: str) -> float:
    import re

    import jiwer

    norm = lambda s: re.sub(r"[^\w\s]", " ", s.lower()).split()  # noqa: E731
    r, h = norm(ref), norm(hyp)
    return 100 * jiwer.wer(" ".join(r), " ".join(h) if h else "x")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/v1")
    ap.add_argument("--out", default="hf/samples")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pool", type=int, default=60, help="candidate speakers per category")
    ap.add_argument("--top", type=int, default=4, help="cleanest candidates that are cloned and scored")
    ap.add_argument("--voices", type=int, default=1, help="final voices per category")
    ap.add_argument("--sentences", type=int, default=1, help="final sentences per voice")
    a = ap.parse_args()
    out = Path(a.out)

    from donglaotts import DongLaoTTS

    tts = DongLaoTTS.from_pretrained(a.weights, variant="student", device=a.device)
    sc = Scorers(a.device)
    manifest = {}
    for cat in ("vi", "en", "mix"):
        cands = candidates(cat, a.pool)
        for c in cands:
            c["utmos"] = sc.mos(c["wav"])
        # cleanest per gender (the English corpus has no gender label: one pool)
        groups = {}
        for c in sorted(cands, key=lambda c: -c["utmos"]):
            groups.setdefault(c["gender"], []).append(c)
        sel = [c for g in groups.values() for c in g[: max(1, a.top // len(groups))]]
        print(f"[{cat}] {len(cands)} candidates, scoring {len(sel)} refs", flush=True)
        for c in sel:
            voice = tts.encode_voice(c["wav"], SR)
            c["gens"] = []
            for ti, text in enumerate(TEXTS[cat]):
                g = tts.synthesize(text, voice, seed=ti).audio.reshape(-1).astype(np.float32)
                hyp = sc.transcribe(g, LANG[cat])
                c["gens"].append(
                    dict(text=text, wav=g, wer=wer(text, hyp), utmos=sc.mos(g), sim=sc.sim(c["wav"], g), asr=hyp)
                )
            c["score"] = float(np.mean([x["sim"] + 0.1 * x["utmos"] - 0.01 * min(x["wer"], 50) for x in c["gens"]]))
            print(
                f"  {c['speaker']} {c['gender']:6} refMOS {c['utmos']:.2f} score {c['score']:.3f} "
                f"WER {np.mean([x['wer'] for x in c['gens']]):.1f} SIM {np.mean([x['sim'] for x in c['gens']]):.3f}",
                flush=True,
            )
        # final: the best voice(s) overall, then the best sentence(s) of each
        final = sorted(sel, key=lambda c: -c["score"])[: a.voices]
        d = out / cat
        d.mkdir(parents=True, exist_ok=True)
        manifest[cat] = []
        for vi, c in enumerate(final, 1):
            sf.write(d / f"ref_{vi}.wav", c["wav"], SR, subtype="PCM_16")
            gens = sorted(c["gens"], key=lambda x: -(x["sim"] + 0.1 * x["utmos"] - 0.01 * min(x["wer"], 50)))
            items = []
            for gi, x in enumerate(gens[: a.sentences], 1):
                sf.write(d / f"gen_{vi}_{gi}.wav", x["wav"], SR, subtype="PCM_16")
                items.append(
                    dict(
                        file=f"{cat}/gen_{vi}_{gi}.wav",
                        text=x["text"],
                        wer=round(x["wer"], 1),
                        utmos=round(x["utmos"], 2),
                        sim=round(x["sim"], 3),
                        asr=x["asr"],
                    )
                )
            manifest[cat].append(
                dict(
                    ref=f"{cat}/ref_{vi}.wav",
                    speaker=c["speaker"],
                    gender=c["gender"],
                    ref_utmos=round(c["utmos"], 2),
                    clones=items,
                )
            )
    (out / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
