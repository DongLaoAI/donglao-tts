"""Turn training checkpoints into a release directory (the layout of the Hugging Face repo).

    donglaotts export --teacher runs/teacher/checkpoint_00400000.pt --student runs/student/checkpoint_00200000.pt \
        --codec weights/v1/pytorch/codec --phonemes weights/v1/pytorch/phonemes.json --out release/DongLao-TTS-v1

Per model (teacher/, student/):
    model.safetensors        fp32 inference weights (EMA applied), keys `flow_lm.*`
    model.bf16.safetensors   the same in bfloat16 (half the size)
    checkpoint.pt            {"step", "model", "ema"}: training checkpoint (resume / fine-tune / distil), without optimiser
    config.yaml              model config (relative paths: codec/, phonemes.json)
Shared: codec/ (config.json + model.safetensors), phonemes.json.
"""

import json
import shutil
from pathlib import Path
from typing import Annotated

import safetensors.torch
import torch
import typer

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)

LEGACY_RENAMES = {"flow_lm.speaker_proj_weight": "flow_lm.voice_proj_weight"}


def upgrade_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename tensors of checkpoints trained before the public release."""
    return {LEGACY_RENAMES.get(k, k): v for k, v in state.items()}


def export_model(checkpoint: Path, out_dir: Path, config: Path) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = upgrade_state(dict(payload["model"]))
    ema = upgrade_state(dict(payload["ema"])) if payload.get("ema") else {}
    merged = {**model, **ema}  # the EMA shadow replaces the raw weights it tracks
    flow_lm = {k: v.detach().float().contiguous() for k, v in merged.items() if k.startswith("flow_lm.")}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"format": "pt", "step": str(payload.get("step", 0))}
    safetensors.torch.save_file(flow_lm, str(out_dir / "model.safetensors"), metadata=meta)
    safetensors.torch.save_file(
        {k: v.to(torch.bfloat16) for k, v in flow_lm.items()}, str(out_dir / "model.bf16.safetensors"), metadata=meta
    )
    torch.save({"step": payload.get("step", 0), "model": model, "ema": ema or None}, out_dir / "checkpoint.pt")
    shutil.copy(config, out_dir / "config.yaml")
    n = sum(v.numel() for v in flow_lm.values())
    return {"step": payload.get("step", 0), "params": n}


@app.command()
def main(
    out: Annotated[Path, typer.Option(help="release directory to write")],
    teacher: Annotated[Path, typer.Option(help="teacher checkpoint (.pt)")],
    student: Annotated[Path, typer.Option(help="student checkpoint (.pt)")],
    codec: Annotated[Path, typer.Option(help="codec directory (config.json + model.safetensors)")] = Path(
        "weights/v1/pytorch/codec"
    ),
    phonemes: Annotated[Path, typer.Option(help="phoneme vocabulary json")] = Path("weights/v1/pytorch/phonemes.json"),
):
    from donglaotts.utils.config import CONFIGS_DIR

    release, out = out, out / "pytorch"  # the release folder holds one sub-folder per format
    info = {}
    for name, ckpt in (("teacher", teacher), ("student", student)):
        info[name] = export_model(ckpt, out / name, CONFIGS_DIR / f"{name}.yaml")
        typer.echo(f"{name}: step {info[name]['step']}, {info[name]['params'] / 1e6:.1f}M params -> {out / name}")
    if codec.resolve() != (out / "codec").resolve():
        shutil.copytree(codec, out / "codec", dirs_exist_ok=True)
    if phonemes.resolve() != (out / "phonemes.json").resolve():
        shutil.copy(phonemes, out / "phonemes.json")
    (release / "release.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    app()
