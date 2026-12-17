"""Pick the built-in preset voices from a bank of synthetic reference speakers and write src/donglaotts/voices/.

    CUDA_VISIBLE_DEVICES=1 python3 scripts/make_presets.py --bank /path/to/speakers --per-stratum 6 ...

Selection (objective, not by ear): for every gender x age stratum take random candidates whose reference is >= 5 s, clone each with the student on
fixed Vietnamese sentences, score UTMOS / Whisper WER / speaker similarity, keep the ones that clone well, then pick the most different from each
other (farthest point on the speaker embeddings of the bank). Output: <id>.npy (voice prompt latents [F, 64]), <id>.flac (the reference clip, for
listening), presets.json (names, gender, age, pitch, region, scores). `region` is left empty: the bank carries no regional label.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent))
from make_samples import Scorers, to24k, wer  # noqa: E402

from donglaotts.prompt import trim_prompt  # noqa: E402

SENT = [
    "Xin chào các bạn, hôm nay trời đẹp quá, chúng ta cùng đi dạo nhé.",
    "Cảm ơn quý khách đã gọi đến, chúng tôi sẽ hỗ trợ ngay.",
]
AGE_VI = {"teenager": "Thiếu niên", "young adult": "Trẻ", "middle-aged": "Trung niên", "elderly": "Lớn tuổi"}
PITCH_VI = {"high pitch": "Cao", "moderate pitch": "Vừa", "low pitch": "Trầm", "very low pitch": "Rất trầm"}
NAMES = {
    "female": [
        "Như Ái",
        "Lan Anh",
        "Thu Hà",
        "Minh Thư",
        "Bảo Ngọc",
        "Khánh Linh",
        "Thanh Hương",
        "Ngọc Mai",
        "Thanh Trúc",
        "Phương Thảo",
        "Diệu Linh",
        "Quỳnh Chi",
        "Hải Yến",
        "Mỹ Duyên",
        "Kim Ngân",
        "Thùy Dương",
        "Bích Hạnh",
        "Cẩm Tú",
        "Đan Thanh",
        "Gia Hân",
        "Huyền My",
        "Ánh Tuyết",
        "Như Quỳnh",
        "Tuyết Lan",
        "Hoài An",
        "Thanh Vân",
        "Yến Nhi",
        "Mai Phương",
        "Ngọc Hân",
        "Kim Oanh",
        "Thúy Hằng",
    ],
    "male": [
        "Hoàng Nam",
        "Minh Quân",
        "Đức Anh",
        "Quang Huy",
        "Tuấn Kiệt",
        "Gia Bảo",
        "Thành Đạt",
        "Văn Long",
        "Hữu Phước",
        "Anh Khoa",
        "Bảo Long",
        "Công Danh",
        "Duy Khánh",
        "Hải Đăng",
        "Khôi Nguyên",
        "Nhật Minh",
        "Phúc Thịnh",
        "Quốc Bình",
        "Tấn Phát",
        "Trọng Nghĩa",
        "Việt Hùng",
        "Xuân Trường",
        "Đình Phong",
        "Mạnh Cường",
        "Hiếu Thảo",
        "Tấn Tài",
        "Thế Vinh",
        "Trung Kiên",
        "Văn Toàn",
        "Ngọc Sơn",
    ],
}


def slug(name: str) -> str:
    import re
    import unicodedata

    s = unicodedata.normalize("NFD", name.replace("Đ", "D").replace("đ", "d"))
    return re.sub(r"[^a-z0-9]+", "-", "".join(c for c in s if unicodedata.category(c) != "Mn").lower()).strip("-")


def farthest(embs: np.ndarray, k: int, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    first = int(rng.integers(len(embs)))
    chosen, d = [first], 1 - embs @ embs[first]
    while len(chosen) < min(k, len(embs)):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, 1 - embs @ embs[nxt])
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True, help="folder of reference speakers (bank.json + audio)")
    ap.add_argument("--weights", default="weights/v1")
    ap.add_argument("--out", default="src/donglaotts/voices")
    ap.add_argument(
        "--plan",
        default="5,6,4,3",
        help="voices per gender for: teenager,young adult,middle-aged,elderly (order: young adult, middle-aged, elderly, teenager)",
    )
    ap.add_argument("--cand-factor", type=int, default=5)
    ap.add_argument("--n-sent", type=int, default=2, help="test sentences per candidate (1-2)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    bank = Path(a.bank)
    spk = json.loads((bank / "bank.json").read_text())["speakers"]
    plan = dict(zip(["young adult", "middle-aged", "elderly", "teenager"], map(int, a.plan.split(","))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    from donglaotts import DongLaoTTS

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tts = DongLaoTTS.from_pretrained(a.weights, device=dev)
    sc = Scorers(dev)
    chosen = []
    for gender in ("female", "male"):
        for age, need in plan.items():
            if need == 0:
                continue
            pool = [s for s in spk if s["gender"] == gender and s["age"] == age and s["ref_sec"] >= 5.0]
            cands = rng.sample(pool, min(len(pool), need * a.cand_factor))
            scored = []
            for s in cands:
                wav, sr = sf.read(bank / s["ref_audio"], dtype="float32", always_2d=True)
                wav24 = to24k(wav.mean(1), sr)
                voice = tts.encode_voice(wav24, sample_rate=24000)
                mos, wers, sims = [], [], []
                for k, text in enumerate(SENT[: a.n_sent]):
                    y = tts.synthesize(text, voice, seed=k).audio
                    mos.append(sc.mos(y))
                    wers.append(wer(text, sc.transcribe(y, "vi")))
                    sims.append(sc.sim(wav24[: 5 * 24000], y))
                scored.append((s, float(np.mean(mos)), float(np.mean(wers)), float(np.mean(sims)), wav24, voice))
                print(
                    f"{gender} {age} {s['speaker_id']}: utmos {scored[-1][1]:.2f} wer {scored[-1][2]:.1f} sim {scored[-1][3]:.2f}",
                    flush=True,
                )
            good = sorted(scored, key=lambda t: (t[2] > 10, -(t[1] / 5 + t[3])))[
                : max(need * 2, need)
            ]  # clones that work, best first
            embs = np.stack([np.asarray(g[0]["embedding"], np.float32) for g in good])
            embs /= np.linalg.norm(embs, axis=1, keepdims=True)
            chosen += [(gender, age, good[i]) for i in farthest(embs, need, a.seed)]

    used = {}
    for gender, age, (s, mos, w, sim, wav24, voice) in sorted(chosen, key=lambda c: (c[0], list(plan).index(c[1]))):
        name = NAMES[gender][used.setdefault(gender, 0)]
        used[gender] += 1
        vid = slug(name)
        np.save(out / f"{vid}.npy", voice.cpu().numpy().astype(np.float32))
        sf.write(
            out / f"{vid}.flac", trim_prompt(wav24, 24000), 24000, subtype="PCM_16"
        )  # the audio the prompt is made from
        yield_item = dict(
            id=vid, name=name, gender=gender, age=AGE_VI[age], age_en=age, pitch=PITCH_VI.get(s["pitch"], s["pitch"]), region="",
            source=s["speaker_id"], ref_text=s["ref_text"], utmos=round(mos, 2), wer=round(w, 1), sim=round(sim, 2),
        )  # fmt: skip
        (out / "_items.jsonl").open("a").write(json.dumps(yield_item, ensure_ascii=False) + "\n")
    items = [json.loads(line) for line in (out / "_items.jsonl").read_text().splitlines()]
    (out / "_items.jsonl").unlink()
    (out / "presets.json").write_text(json.dumps({"version": 1, "voices": items}, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(items)} presets -> {out}")


if __name__ == "__main__":
    main()
