"""Turn v2 training checkpoints into a release directory (weights/v2, the layout of the Hugging Face repo).

    python -m donglaottsv2.export --teacher runs/teacher_v2/checkpoint_00400000.pt \
        --student runs/student_v2/checkpoint_00200000.pt --codec weights/v1/pytorch/codec \
        --speaker-encoder weights/speaker_encoder --phonemes weights/v1/pytorch/phonemes.json --out weights/v2

Same files as v1 (see `donglaotts.export`) plus `pytorch/speaker_encoder/`.
"""

import json
import shutil
from pathlib import Path
from typing import Annotated

import typer

from donglaotts.export import export_model

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)
CONFIGS_DIR = Path(__file__).parent / "config"


@app.command()
def main(
    out: Annotated[Path, typer.Option(help="release directory to write")],
    teacher: Annotated[Path, typer.Option(help="teacher checkpoint (.pt)")],
    student: Annotated[Path, typer.Option(help="student checkpoint (.pt)")],
    codec: Annotated[Path, typer.Option(help="codec directory (config.json + model.safetensors)")],
    speaker_encoder: Annotated[Path, typer.Option(help="speaker encoder directory (config.json + model.safetensors)")],
    phonemes: Annotated[Path, typer.Option(help="phoneme vocabulary json")],
):
    release, out = out, out / "pytorch"
    info = {}
    for name, ckpt in (("teacher", teacher), ("student", student)):
        info[name] = export_model(ckpt, out / name, CONFIGS_DIR / f"{name}.yaml")
        typer.echo(f"{name}: step {info[name]['step']}, {info[name]['params'] / 1e6:.1f}M params -> {out / name}")
    for src, dst in ((codec, "codec"), (speaker_encoder, "speaker_encoder")):
        shutil.copytree(src, out / dst, dirs_exist_ok=True)
    shutil.copy(phonemes, out / "phonemes.json")
    (release / "release.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    app()
