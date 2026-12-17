"""`donglaotts` command line.

donglaotts say "Xin chào" --voice ref.wav --out out.wav     synthesise
donglaotts serve                                            REST API + web UI
donglaotts download <hf-repo> --out weights/v1              fetch released weights
donglaotts align | pack | phonemize                         build a training set (docs/DATA.md)
donglaotts train configs/train/teacher.yaml                 train the teacher / the student (docs/TRAINING.md)
donglaotts export                                           checkpoints -> release directory
donglaotts export-onnx                                     release student -> ONNX (CPU runtime)
"""

import logging
import os
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    pretty_exceptions_enable=False,
    help="DongLao-TTS: Vietnamese + English zero-shot voice-cloning TTS.",
)


@app.command()
def say(
    text: Annotated[str, typer.Argument(help="text to speak (Vietnamese, English or mixed); '-' reads stdin")],
    voice: Annotated[
        Path,
        typer.Option(
            "--voice",
            "-v",
            help="reference clip to clone (wav/flac/ogg; up to 5 s, ended at a pause), a saved .npy voice, or a built-in voice: preset:hoang-nam (see `donglaotts voices`)",
        ),
    ],
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("out.wav"),
    weights: Annotated[
        str,
        typer.Option(
            help="release directory or Hugging Face repo id; a repo ending in -onnx (or a folder holding lm_step.onnx) runs on ONNX Runtime without PyTorch"
        ),
    ] = "weights/v1",
    backend: Annotated[
        str, typer.Option(help="auto | torch | onnx (auto: onnx for an ONNX repo/folder, else torch)")
    ] = "auto",
    variant: Annotated[str, typer.Option(help="student (fast) | teacher (best quality); torch only")] = "student",
    temperature: Annotated[float | None, typer.Option(help="default: student 0.5, teacher 0.7")] = None,
    cfg: Annotated[
        float | None, typer.Option(help="classifier-free guidance; default: student 1.0, teacher 2.0")
    ] = None,
    seed: Annotated[int | None, typer.Option()] = None,
    max_seconds: Annotated[float, typer.Option(help="cap per sentence")] = 20.0,
    device: Annotated[str | None, typer.Option(help="cuda | cpu (default: cuda when available)")] = None,
    save_voice: Annotated[Path | None, typer.Option(help="also save the encoded voice prompt (.npy) for reuse")] = None,
    phonemes: Annotated[
        bool,
        typer.Option("--phonemes", help="TEXT is a phoneme string (e.g. a corrected sea-g2p reading), spoken as it is"),
    ] = False,
    show_phonemes: Annotated[
        bool, typer.Option(help="print the phonemes of TEXT before speaking (to copy and correct)")
    ] = False,
):
    """Synthesise `text` in the voice of a reference clip."""
    import sys

    from donglaotts import Phonemes, phonemize

    logging.basicConfig(level=logging.WARNING)
    if backend not in ("auto", "torch", "onnx"):
        raise typer.BadParameter("backend must be auto, torch or onnx")
    onnx_folder = next(
        (p for p in (Path(weights), Path(weights) / "onnx" / "student") if (p / "lm_step.onnx").exists()), None
    )  # `weights/v1/onnx/student` itself, or a release folder that contains it
    use_onnx = backend == "onnx" or (
        backend == "auto" and (weights.rstrip("/").endswith("-onnx") or (Path(weights) / "lm_step.onnx").exists())
    )
    if use_onnx and variant != "student":
        raise typer.BadParameter("the ONNX build only has the student (use --backend torch for the teacher)")
    if text == "-":
        text = sys.stdin.read()
    if show_phonemes and not phonemes:
        typer.echo(f"phonemes: {phonemize(text)}")
    if phonemes:
        text = Phonemes(text.strip())
    if use_onnx:  # only the ONNX files are downloaded; PyTorch is not imported
        from donglaotts.onnx import OnnxTTS

        onnx = OnnxTTS.from_pretrained(str(onnx_folder) if onnx_folder else weights)
        is_saved = voice.suffix == ".npy" or str(voice).startswith("preset:")
        latents = OnnxTTS.load_voice(str(voice)) if is_saved else onnx.encode_voice(voice)
        if save_voice:
            OnnxTTS.save_voice(save_voice, latents)
        kw = dict(temp=temperature, max_sec=max_seconds, seed=seed or 0)
        wav = onnx.synthesize_long(text, latents, **kw)  # sentences are split; a Phonemes value stays one utterance
        onnx.save(out, wav)
        typer.echo(f"wrote {out} ({len(wav) / onnx.sample_rate:.2f} s, onnx)")
        return
    from donglaotts import DongLaoTTS

    tts = DongLaoTTS.from_pretrained(weights, variant=variant, device=device)
    is_saved = voice.suffix == ".npy" or str(voice).startswith("preset:")
    latents = DongLaoTTS.load_voice(str(voice)) if is_saved else tts.encode_voice(voice)
    if save_voice:
        DongLaoTTS.save_voice(save_voice, latents)
    result = tts.synthesize(text, latents, temperature=temperature, cfg=cfg, seed=seed, max_seconds=max_seconds)
    DongLaoTTS.save_wav(out, result)
    typer.echo(f"wrote {out} ({result.seconds:.2f} s, {result.chunks} chunk(s))")
    if not result.eos_fired:
        typer.echo("warning: the model never ended the sentence (hit --max-seconds); check the text", err=True)


@app.command()
def voices(
    gender: Annotated[str | None, typer.Option(help="female | male")] = None,
    region: Annotated[str | None, typer.Option(help="bac | nam")] = None,
):
    """List the built-in voices (use one as --voice preset:<id>)."""
    from donglaotts.voices import REGION_VI, presets

    for p in presets():
        if (gender and p["gender"] != gender) or (region and p["region"] != region):
            continue
        typer.echo(
            f"preset:{p['id']:<14} {p['name']:<14} {p['gender']:<7} {p['age']:<11} {p['pitch']:<9} {REGION_VI[p['region']]}"
        )


@app.command()
def serve(
    weights: Annotated[
        str,
        typer.Option(
            help="release folder or Hugging Face repo (OWNER/DongLao-TTS-v1): a repo is downloaded on first use, one format per model; default weights/v1 if it exists, else DongLao/DongLao-TTS-v1"
        ),
    ] = "",
    variants: Annotated[
        str,
        typer.Option(
            help="models to serve, comma list of student, teacher, onnx, gguf-f16, gguf-q8_0, gguf-f32 (the first loads at start); empty = every format found in --weights"
        ),
    ] = "",
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    device: Annotated[str | None, typer.Option()] = None,
    voices_dir: Annotated[str, typer.Option(help="where saved voices live")] = "voices",
    api_key: Annotated[
        str | None, typer.Option(help="require 'Authorization: Bearer <key>' (or env DONGLAOTTS_API_KEY)")
    ] = None,
    max_chars: Annotated[int, typer.Option()] = 2000,
    preload: Annotated[bool, typer.Option(help="load the models at start instead of on first request")] = True,
):
    """Run the web UI (http://HOST:PORT/) and the REST API (http://HOST:PORT/docs)."""
    import uvicorn

    from donglaotts.serve.app import create_app

    logging.basicConfig(level=logging.INFO)
    if host not in ("127.0.0.1", "localhost") and not (api_key or os.environ.get("DONGLAOTTS_API_KEY")):
        typer.echo("warning: listening on a public interface without --api-key: anyone can use the server", err=True)
    application = create_app(
        weights,
        [v.strip() for v in variants.split(",") if v.strip()],
        device,
        voices_dir,
        api_key,
        max_chars,
        preload=preload,
    )
    uvicorn.run(application, host=host, port=port, log_level="info")


@app.command()
def download(
    repo: Annotated[str, typer.Argument(help="base Hugging Face repo id, e.g. OWNER/DongLao-TTS-v1")],
    formats: Annotated[
        str,
        typer.Option(
            help="REQUIRED, only what you will run (nothing is fetched by default): comma list of pytorch, checkpoints (checkpoint.pt, same repo as pytorch), onnx, f32-gguf, f16-gguf, q8_0-gguf (gguf = f16-gguf)"
        ),
    ],
    out: Annotated[Path, typer.Option(help="local directory")] = Path("weights/v1"),
    variants: Annotated[str, typer.Option(help="pytorch/checkpoints: student, teacher or student,teacher")] = "student",
    revision: Annotated[str | None, typer.Option()] = None,
):
    """Download a release. Each format is its own repo: `<repo>`, `<repo>-onnx`, `<repo>-f16-gguf`, ... (see donglaotts.hub)."""
    from donglaotts.hub import download_release

    path = download_release(repo, out, formats.split(","), variants.split(","), revision)
    typer.echo(f"downloaded to {path}")


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="training config (configs/train/teacher.yaml or student.yaml)")],
):
    """Train (or resume) a run. Use `torchrun --nproc-per-node N -m donglaotts.training.train CONFIG` for several GPUs."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from donglaotts.training.train import main as train_main

    train_main(str(config))


_EXTRAS = {
    "torch": "torch", "torchaudio": "torch", "safetensors": "torch", "einops": "torch", "sphn": "torch", "pydantic": "torch",
    "scipy": "torch", "fastapi": "serve", "uvicorn": "serve", "multipart": "serve", "onnx": "export", "onnxruntime": "onnx",
    "transformers": "data",
}  # fmt: skip


def _hint(exc: ModuleNotFoundError) -> str | None:
    extra = _EXTRAS.get((exc.name or "").split(".")[0])
    if extra is None:
        return None
    return f'missing package \'{exc.name}\': install the extra with  pip install "donglaotts[{extra}]"  (or: uv pip install "donglaotts[{extra}]")'


def _register_data_commands() -> None:
    """Data / export commands. Their modules need the PyTorch extra, so each one is imported only when it is the command being run (a
    `say` on ONNX never loads PyTorch); without the extra the command is still listed and prints how to install it."""
    import importlib

    specs = [
        ("align", "donglaotts.data.align", "Add word timestamps to a (audio, transcript) manifest by CTC forced alignment."),
        ("pack", "donglaotts.data.pack", "Encode an aligned manifest into the packed latent store used for training."),
        ("phonemize", "donglaotts.data.phonemize", "Precompute the phoneme tables of the packed train manifest and the validation manifest."),
        ("export", "donglaotts.export", "Training checkpoints -> release directory (safetensors fp32/bf16, .pt, config, codec)."),
        ("export-onnx", "donglaotts.onnx.export", "Release student/teacher -> ONNX graphs for CPU inference (needs the export extra)."),
    ]  # fmt: skip
    import sys

    wanted = next(
        (a for a in sys.argv[1:] if not a.startswith("-")), None
    )  # import only the module of the command being run
    for name, module, help_ in specs:
        if name != wanted:
            app.command(name, help=help_, context_settings={"allow_extra_args": True, "ignore_unknown_options": True})(
                lambda: None
            )
            continue
        try:
            app.command(name, help=help_)(importlib.import_module(module).main)
        except ModuleNotFoundError as exc:
            msg = _hint(exc) or str(exc)

            def stub(msg: str = msg):
                typer.echo(msg, err=True)
                raise typer.Exit(1)

            app.command(
                name,
                help=f"{help_} (needs the torch extra)",
                context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
            )(stub)


def main() -> None:
    _register_data_commands()
    try:
        app()
    except ModuleNotFoundError as exc:
        msg = _hint(exc)
        if msg is None:
            raise
        typer.echo(msg, err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
