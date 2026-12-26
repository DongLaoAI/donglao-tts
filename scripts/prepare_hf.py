#!/usr/bin/env python3
"""Stage the release for Hugging Face: one upload folder per repository, each with a Vietnamese README.md (the default card) and an English README.en.md.

    python scripts/prepare_hf.py --owner MY_HF_NAME [--weights weights/v1] [--out hf_release]
    python scripts/prepare_hf.py --owner MY_HF_NAME --weights weights/v2       # DongLao-TTS-v2

Creates (files are hard-linked from --weights, so no extra disk space; copied when that is not possible):
    hf_release/DongLao-TTS-v1               PyTorch student + teacher (safetensors), codec, phonemes
    hf_release/DongLao-TTS-v1-onnx          ONNX student
    hf_release/DongLao-TTS-v1-f32-gguf / -f16-gguf / -q8_0-gguf
    hf_release/upload.sh                    the `huggingface-cli upload` commands (nothing is uploaded by this script)
Model cards come from hf/*.md and hf/partials/*.md ({{OWNER}}, {{BASE}}, {{partial:name}} placeholders).
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "hf"
PRECISIONS = {
    "f32": dict(
        SIZE="152 MiB",
        RTF="0.043",
        FIRST="28 ms",
        RAM="178 MiB",
        NOTE_EN="Reference precision.",
        NOTE_VI="Độ chính xác tham chiếu.",
    ),
    "f16": dict(
        SIZE="77 MiB",
        RTF="0.043",
        FIRST="26 ms",
        RAM="104 MiB",
        NOTE_EN="Recommended: the same quality as f32 in our test.",
        NOTE_VI="Khuyến nghị: chất lượng bằng f32 trong bài đo của chúng tôi.",
    ),
    "q8_0": dict(
        SIZE="60 MiB",
        RTF="0.036",
        FIRST="19 ms",
        RAM="87 MiB",
        NOTE_EN="Smallest and fastest: backbone q8_0, flow head and decoder f16.",
        NOTE_VI="Nhỏ và nhanh nhất: backbone q8_0, flow head và decoder f16.",
    ),
}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


LOGO = (
    '<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.png">'
    '<img src="assets/logo.png" width="420" alt="DongLao-TTS"></picture></p>'
)
LANGSWITCH = {"vi": "**Tiếng Việt** | [English](README.en.md)", "en": "[Tiếng Việt](README.md) | **English**"}
CATS = {
    "vi": dict(vi="Chỉ tiếng Việt", en="Vietnamese only"),
    "en": dict(vi="Chỉ tiếng Anh", en="English only"),
    "mix": dict(vi="Trộn tiếng Việt và tiếng Anh", en="Vietnamese + English mixed"),
}
GENDER = {"vi": {"male": "nam", "female": "nữ"}, "en": {"male": "male", "female": "female"}}
LABEL = {
    "vi": dict(voice="Giọng", ref="Giọng tham chiếu", say="Câu"),
    "en": dict(voice="Voice", ref="Reference voice", say="Sentence"),
}


def audio(base: str, rel: str) -> str:
    url = f"https://huggingface.co/{base}/resolve/main/samples/{rel}"
    return f'<audio controls preload="none" src="{url}"></audio>'


def samples_md(lang: str, base: str, folder: str = "samples") -> str:
    """Reference voice -> clone, stacked vertically (renders well on any card width); data: hf/<folder>/samples.json (v1: samples, v2: samples_v2)."""
    data = json.loads((HF / folder / "samples.json").read_text(encoding="utf-8"))
    lab = LABEL[lang]
    out = []
    for cat, voices in data.items():
        out.append(f"### {CATS[cat][lang]}\n")
        for n, v in enumerate(voices, 1):
            g = GENDER[lang].get(v["gender"], "")
            out.append(f"**{lab['voice']} {n}**" + (f" ({g})" if g else "") + "\n")
            out.append(f"{lab['ref']}:<br>{audio(base, v['ref'])}\n")
            for i, c in enumerate(v["clones"], 1):
                out.append(f'{lab["say"]} {i}: *"{c["text"]}"*<br>{audio(base, c["file"])}\n')
    return "\n".join(out)


def voices_md(lang: str) -> str:
    """Summary of the built-in voices (src/donglaotts/voices/voices.json): one row per language / gender / region group, with a few ids.
    The full list is far too long for a model card (`donglaotts voices`, or voices.json)."""
    path = ROOT / "src" / "donglaotts" / "voices" / "voices.json"
    vs = json.loads(path.read_text(encoding="utf-8"))["voices"] if path.exists() else []
    vi = lang == "vi"
    lang_name = {"vi": "Tiếng Việt" if vi else "Vietnamese", "en": "Tiếng Anh" if vi else "English"}
    gender = {"female": "Nữ" if vi else "Female", "male": "Nam" if vi else "Male"}
    region = {
        "bac": "Bắc" if vi else "North",
        "trung": "Trung" if vi else "Central",
        "nam": "Nam" if vi else "South",
        "": "-",
    }
    groups: dict[tuple, list] = {}
    for v in vs:
        groups.setdefault((v["lang"], v["gender"], v["region"]), []).append(v["id"])
    order = sorted(groups, key=lambda k: (k[0] != "vi", k[1], k[2] == "", ["bac", "trung", "nam", ""].index(k[2])))
    cols = (
        ["Ngôn ngữ", "Giới tính", "Vùng miền", "Số giọng", "Ví dụ id"]
        if vi
        else ["Language", "Gender", "Region", "Voices", "Example ids"]
    )
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k in order:
        ids = groups[k]
        label = region[k[2]] if k[0] == "vi" else "-"
        if k[0] == "vi" and not k[2]:
            label = "chưa gán" if vi else "not labelled"
        rows.append(
            f"| {lang_name[k[0]]} | {gender[k[1]]} | {label} | {len(ids)} | "
            + ", ".join(f"`{i}`" for i in ids[:3])
            + " |"
        )
    return "\n".join(rows)


def render(template: str, lang: str, values: dict[str, str]) -> str:
    text = (HF / template).read_text(encoding="utf-8")
    text = re.sub(
        r"\{\{partial:(\w+)\}\}",
        lambda m: (HF / "partials" / f"{m.group(1)}.{lang}.md").read_text(encoding="utf-8"),
        text,
    )
    values = dict(
        values,
        logo=LOGO,
        langswitch=LANGSWITCH[lang],
        samples=samples_md(lang, values["BASE"], "samples_v2" if "-v2" in template else "samples"),
        presets_table=voices_md(lang),
        VOICE_COUNT=str(
            len(
                json.loads((ROOT / "src" / "donglaotts" / "voices" / "voices.json").read_text(encoding="utf-8"))[
                    "voices"
                ]
            )
        ),
    )
    # partials may contain placeholders too: substitute until stable
    for _ in range(3):
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[^}]+\}\}", text)
    assert not left, f"{template}: unresolved {left}"
    return text


def write_cards(dst: Path, tpl: str, values: dict[str, str]) -> None:
    """Vietnamese is the default card (README.md); English is README.en.md."""
    (dst / "assets").mkdir(parents=True, exist_ok=True)
    for name in ("logo.png", "logo_dark.png"):  # PNG renders of assets/logo.svg / logo_dark.svg (HF shows PNG reliably)
        link(ROOT / "assets" / "png" / name, dst / "assets" / name)
    for lang, name in (("vi", "README.md"), ("en", "README.en.md")):
        (dst / name).write_text(render(f"{tpl}.{lang}.md", lang, values), encoding="utf-8")


def size_of(path: Path) -> str:
    """Download size of a staged repository (cards and logos not counted), as written on the v2 cards."""
    files = [f for f in path.rglob("*") if f.is_file() and f.suffix != ".md" and "assets" not in f.parts]
    mib = sum(f.stat().st_size for f in files) / 2**20
    return f"{mib / 1024:.1f} GiB" if mib >= 1024 else f"{mib:.0f} MiB"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True, help="Hugging Face user or organisation")
    ap.add_argument("--github-owner", default=None, help="GitHub owner of the code repository (default: --owner)")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "v1"))
    ap.add_argument("--out", default=str(ROOT / "hf_release"))
    ap.add_argument("--name", default=None, help="repository name (default: DongLao-TTS-v1 or -v2, from the weights)")
    a = ap.parse_args()
    w, out = Path(a.weights), Path(a.out)
    v2 = (w / "pytorch" / "speaker_encoder").is_dir()
    a.name = a.name or ("DongLao-TTS-v2" if v2 else "DongLao-TTS-v1")
    cards: list[tuple[Path, str, dict[str, str]]] = []  # written once every file is staged (v2 cards state the sizes)
    base = f"{a.owner}/{a.name}"
    common = dict(OWNER=a.github_owner or a.owner, BASE=base)
    pt = w / "pytorch"
    jobs: list[tuple[str, str]] = []

    d = out / a.name  # PyTorch
    for v in ("student", "teacher"):
        for f in ("model.safetensors", "model.bf16.safetensors", "config.yaml", "checkpoint.pt"):
            link(pt / v / f, d / v / f)
    for f in (pt / "codec").iterdir():
        link(f, d / "codec" / f.name)
    link(pt / "phonemes.json", d / "phonemes.json")
    link(w / "release.json", d / "release.json")
    if v2:
        for f in (pt / "speaker_encoder").iterdir():
            link(f, d / "speaker_encoder" / f.name)
    samples = HF / ("samples_v2" if v2 else "samples")  # uploaded as samples/ in the main repository
    for f in samples.rglob("*"):
        if f.is_file():
            link(f, d / "samples" / f.relative_to(samples))
    cards.append((d, "DongLao-TTS-v2" if v2 else "DongLao-TTS-v1", common))
    jobs.append((a.name, str(d)))

    d = out / f"{a.name}-onnx"
    for f in (w / "onnx" / "student").iterdir():
        link(f, d / f.name)
    cards.append((d, "onnx-v2" if v2 else "onnx", common))
    jobs.append((d.name, str(d)))

    for prec, p in PRECISIONS.items():
        d = out / f"{a.name}-{prec}-gguf"
        link(w / "gguf" / "student" / f"student-{prec}.gguf", d / f"student-{prec}.gguf")
        link(pt / "phonemes.json", d / "phonemes.json")
        vals = dict(
            common,
            PRECISION=prec,
            SIZE=p["SIZE"],
            RTF=p["RTF"],
            FIRST=p["FIRST"],
            RAM=p["RAM"],
            PRECISION_NOTE_EN=p["NOTE_EN"],
            PRECISION_NOTE_VI=p["NOTE_VI"],
        )
        if v2:
            vals = dict(common, PRECISION=prec, SIZE=size_of(d))
        cards.append((d, "gguf-v2" if v2 else "gguf", vals))
        jobs.append((d.name, str(d)))

    sizes = {}
    if v2:
        keys = dict(SIZE_PT="", SIZE_ONNX="-onnx", SIZE_F32="-f32-gguf", SIZE_F16="-f16-gguf", SIZE_Q8="-q8_0-gguf")
        sizes = {k: size_of(out / f"{a.name}{suffix}") for k, suffix in keys.items()}
    for d, template, values in cards:
        write_cards(d, template, {**values, **sizes})

    sh = [
        "#!/usr/bin/env bash",
        "# Uploads every repository. Review the model cards first (license TODOs, OWNER). Add --private for a dry look.",
        "set -euo pipefail",
        "PRIVATE=${PRIVATE:+--private}",
        "",
    ]
    for name, path in jobs:
        sh.append(
            f'huggingface-cli upload {a.owner}/{name} "{path}" . --repo-type model --delete README.vi.md $PRIVATE'
        )
    (out / "upload.sh").write_text("\n".join(sh) + "\n")
    (out / "upload.sh").chmod(0o755)
    for name, path in jobs:
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 2**20
        print(f"{name:34} {size:9.1f} MiB  -> {path}")


if __name__ == "__main__":
    main()
