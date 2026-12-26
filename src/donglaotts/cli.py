"""`donglaotts` command line.

donglaotts say "Xin chào" --voice ref.wav --out out.wav     synthesise
donglaotts serve                                            REST API + web UI
donglaotts download <hf-repo> --out weights/v1              fetch released weights
donglaotts align | pack | phonemize                         build a training set (docs/DATA.md)
donglaotts train configs/train/teacher.yaml                 train the teacher / the student (docs/TRAINING.md)
donglaotts export                                           checkpoints -> release directory
donglaotts export-onnx                                     release student -> ONNX (CPU runtime)
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Only the Python standard library is imported here: `donglaotts say` on ONNX Runtime and `donglaotts download` need
# nothing else. The data / export commands (typer) are imported only when one of them is run.


def _bool(p: argparse.ArgumentParser, name: str, default: bool, help_: str) -> None:
    p.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=default, help=help_)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="donglaotts",
        description="DongLao-TTS: Vietnamese + English zero-shot voice-cloning TTS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)

    s = sub.add_parser(
        "say", help="Synthesise text in the voice of a reference clip.", formatter_class=ap.formatter_class
    )
    s.add_argument("text", help="text to speak (Vietnamese, English or mixed); '-' reads stdin")
    s.add_argument(
        "--voice", "-v", required=True, type=Path,
        help="reference clip to clone (wav/flac/ogg; up to 5 s, ended at a pause), a saved .npy voice, or the id of a built-in voice, e.g. thach-hung (see `donglaotts voices`)",
    )  # fmt: skip
    s.add_argument("--out", "-o", type=Path, default=Path("out.wav"))
    s.add_argument(
        "--weights", default="weights/v1",
        help="release directory (weights/v1, weights/v2) or Hugging Face repo id; a repo ending in -onnx (or a folder holding lm_step.onnx) runs on ONNX Runtime without PyTorch",
    )  # fmt: skip
    s.add_argument(
        "--backend", default="auto", choices=["auto", "torch", "onnx"],
        help="auto: onnx for an ONNX repo/folder, else torch",
    )  # fmt: skip
    s.add_argument("--variant", default="student", help="student (fast) | teacher (best quality); torch only")
    s.add_argument("--temperature", type=float, default=None, help="default: student 0.5, teacher 0.7")
    s.add_argument(
        "--cfg", type=float, default=None, help="classifier-free guidance; default: student 1.0, teacher 2.0"
    )
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--max-seconds", type=float, default=20.0, help="cap per sentence")
    s.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    s.add_argument("--save-voice", type=Path, default=None, help="also save the encoded voice prompt (.npy) for reuse")
    s.add_argument(
        "--phonemes",
        action="store_true",
        help="TEXT is a phoneme string (e.g. a corrected sea-g2p reading), spoken as it is",
    )
    for kind, ms in (("sentence", 400), ("paragraph", 700), ("clause", 220)):
        s.add_argument(
            f"--pause-{kind}",
            type=float,
            default=None,
            metavar="MS",
            help=f"silence after a {kind} in a long text (default {ms} ms; 0 = none)",
        )
    s.add_argument(
        "--lexicon",
        type=Path,
        default=None,
        help='pronunciation dictionary (JSON {"zalo": "da lô", "OTP": "/phonemes/"}); default: $DONGLAOTTS_LEXICON or ./lexicon.json if it exists',
    )
    s.add_argument(
        "--sample-rate",
        type=int,
        choices=[24000, 48000],
        default=24000,
        help="output rate: 24000 = the model's own; 48000 = bandwidth extension with DongLao-AudioSR (pip install 'donglaotts[sr]')",
    )
    s.add_argument(
        "--audiosr",
        default=None,
        help="48 kHz model: a folder or Hub repo id (default: $DONGLAOTTS_AUDIOSR or DongLao/DongLao-AudioSR-v1-onnx)",
    )
    _bool(s, "show-phonemes", False, "print the phonemes of TEXT before speaking (to copy and correct)")
    s.set_defaults(func=say)

    ph = sub.add_parser(
        "phonemes",
        help="Print the phonemes the model reads for a text (after the pronunciation dictionary).",
        formatter_class=ap.formatter_class,
    )
    ph.add_argument("text", help="text; '-' reads stdin")
    ph.add_argument("--lang", default="auto", choices=["auto", "vi", "en"])
    ph.add_argument(
        "--lexicon",
        type=Path,
        default=None,
        help="pronunciation dictionary file (default: $DONGLAOTTS_LEXICON or ./lexicon.json)",
    )
    ph.set_defaults(func=phonemes)

    v = sub.add_parser(
        "voices", help="List the built-in voices (use an id as --voice <id>).", formatter_class=ap.formatter_class
    )
    v.add_argument("--gender", default=None, help="female | male")
    v.add_argument("--region", default=None, help="bac | trung | nam")
    v.add_argument("--lang", default=None, help="vi | en")
    v.set_defaults(func=voices)

    sv = sub.add_parser(
        "serve",
        help="Run the web UI (http://HOST:PORT/) and the REST API (http://HOST:PORT/docs).",
        formatter_class=ap.formatter_class,
    )
    sv.add_argument(
        "--weights", default="",
        help="release folder or Hugging Face repo (OWNER/DongLao-TTS-v1): a repo is downloaded on first use, one format per model; default weights/v1 if it exists, else DongLao/DongLao-TTS-v1, plus weights/v2 if it exists. A comma list serves several releases, e.g. weights/v2,DongLao/DongLao-TTS-v1",
    )  # fmt: skip
    sv.add_argument(
        "--variants", default="",
        help="models to serve, comma list of student, teacher, onnx, gguf-f16, gguf-q8_0, gguf-f32 (the first loads at start); empty = every format found in --weights",
    )  # fmt: skip
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--device", default=None)
    sv.add_argument("--voices-dir", default="voices", help="where saved voices live")
    sv.add_argument("--api-key", default=None, help="require 'Authorization: Bearer <key>' (or env DONGLAOTTS_API_KEY)")
    sv.add_argument("--max-chars", type=int, default=2000)
    sv.add_argument(
        "--lexicon",
        default="lexicon.json",
        help="pronunciation dictionary file (JSON), also edited in the web UI; created when the first entry is saved",
    )
    sv.add_argument(
        "--outputs-dir",
        default="outputs",
        help="where every generated audio is kept, with its settings (history survives a restart); empty = do not keep",
    )
    sv.add_argument(
        "--audiosr",
        default=None,
        help="48 kHz model for sample_rate=48000: a folder or Hub repo id (default: $DONGLAOTTS_AUDIOSR or DongLao/DongLao-AudioSR-v1-onnx)",
    )
    sv.add_argument(
        "--max-outputs", type=int, default=1000, help="keep at most this many generated audios (the oldest are deleted)"
    )
    _bool(
        sv,
        "preload",
        False,
        "load the first model before the web UI starts (default: the UI starts at once; a model is downloaded/loaded when you pick it)",
    )
    sv.set_defaults(func=serve)

    d = sub.add_parser(
        "download",
        help="Download a release. Each format is its own repo: `<repo>`, `<repo>-onnx`, `<repo>-f16-gguf`, ...",
        formatter_class=ap.formatter_class,
    )
    d.add_argument("repo", help="base Hugging Face repo id, e.g. OWNER/DongLao-TTS-v1")
    d.add_argument(
        "--formats", required=True,
        help="REQUIRED, only what you will run (nothing is fetched by default): comma list of pytorch, checkpoints (checkpoint.pt, same repo as pytorch), onnx, f32-gguf, f16-gguf, q8_0-gguf (gguf = f16-gguf)",
    )  # fmt: skip
    d.add_argument("--out", type=Path, default=Path("weights/v1"), help="local directory")
    d.add_argument("--variants", default="student", help="pytorch/checkpoints: student, teacher or student,teacher")
    d.add_argument("--revision", default=None)
    d.set_defaults(func=download)

    t = sub.add_parser("train", help="Train (or resume) a run (torch extra).", formatter_class=ap.formatter_class)
    t.add_argument("config", type=Path, help="training config (configs/train/teacher.yaml or student.yaml)")
    t.set_defaults(func=train)

    for name, _module, help_ in _DATA_COMMANDS:
        sub.add_parser(name, help=f"{help_} (pass --help after the command for its options)", add_help=False)
    return ap


def _write_wav(a: argparse.Namespace, wav, sample_rate: int) -> None:
    """Write the speech as 16-bit wav, extended to 48 kHz when --sample-rate 48000."""
    import numpy as np
    import soundfile as sf

    wav = np.clip(np.asarray(wav, np.float32), -1, 1)
    if a.sample_rate == 48000:
        from donglaotts import superres

        try:
            wav, sample_rate = np.clip(superres.load(a.audiosr).upsample(wav, sample_rate), -1, 1), 48000
        except (ImportError, OSError) as exc:
            _fail(f"--sample-rate 48000: {exc}")
    sf.write(str(a.out), wav, sample_rate, subtype="PCM_16")


def say(a: argparse.Namespace) -> None:
    from donglaotts import Phonemes, phonemize

    logging.basicConfig(level=logging.WARNING)
    if a.lexicon:
        from donglaotts.lexicon import set_lexicon

        if not a.lexicon.is_file():
            _fail(f"--lexicon {a.lexicon}: no such file")
        set_lexicon(a.lexicon)
    weights, voice, variant, text = a.weights, a.voice, a.variant, a.text
    onnx_folder = next(
        (p for p in (Path(weights), Path(weights) / "onnx" / "student") if (p / "lm_step.onnx").exists()), None
    )  # `weights/v1/onnx/student` itself, or a release folder that contains it
    use_onnx = a.backend == "onnx" or (
        a.backend == "auto" and (weights.rstrip("/").endswith("-onnx") or (Path(weights) / "lm_step.onnx").exists())
    )
    if use_onnx and variant != "student":
        _fail("the ONNX build only has the student (use --backend torch for the teacher)")
    if text == "-":
        text = sys.stdin.read()
    if a.show_phonemes and not a.phonemes:
        print(f"phonemes: {phonemize(text)}")
    if a.phonemes:
        text = Phonemes(text.strip())
    pauses = {k: v for k in ("sentence", "paragraph", "clause") if (v := getattr(a, f"pause_{k}")) is not None} or None
    from donglaotts.voices import builtin_id

    is_saved = voice.suffix == ".npy" or builtin_id(voice) is not None  # a built-in voice id, or a saved .npy
    if not voice.exists() and builtin_id(voice) is None:
        _fail(f"voice {str(voice)!r} is not a file and not the id of a built-in voice (list them: donglaotts voices)")
    if use_onnx:  # only the ONNX files are downloaded; PyTorch is not imported
        from donglaotts.onnx import OnnxTTS

        onnx = OnnxTTS.from_pretrained(str(onnx_folder) if onnx_folder else weights)
        latents = onnx.load_voice(str(voice)) if is_saved else onnx.encode_voice(voice)
        if a.save_voice:
            OnnxTTS.save_voice(a.save_voice, latents)
        kw = dict(temp=a.temperature, max_sec=a.max_seconds, seed=onnx.default_seed if a.seed is None else a.seed, pauses=pauses)
        wav = onnx.synthesize_long(text, latents, **kw)  # sentences are split; a Phonemes value stays one utterance
        _write_wav(a, wav, onnx.sample_rate)
        print(f"wrote {a.out} ({len(wav) / onnx.sample_rate:.2f} s, onnx, {a.sample_rate // 1000} kHz)")
        return
    from donglaotts import DongLaoTTS

    tts = DongLaoTTS.from_pretrained(weights, variant=variant, device=a.device)
    latents = tts.load_voice(str(voice)) if is_saved else tts.encode_voice(voice)
    if a.save_voice:
        DongLaoTTS.save_voice(a.save_voice, latents)
    result = tts.synthesize(
        text, latents, temperature=a.temperature, cfg=a.cfg, seed=a.seed, max_seconds=a.max_seconds, pauses=pauses
    )
    _write_wav(a, result.audio, result.sample_rate)
    print(f"wrote {a.out} ({result.seconds:.2f} s, {result.chunks} chunk(s), {a.sample_rate // 1000} kHz)")
    if not result.eos_fired:
        print("warning: the model never ended the sentence (hit --max-seconds); check the text", file=sys.stderr)


def phonemes(a: argparse.Namespace) -> None:
    from donglaotts import phonemize

    if a.lexicon:
        from donglaotts.lexicon import set_lexicon

        set_lexicon(a.lexicon)
    print(phonemize(sys.stdin.read() if a.text == "-" else a.text, a.lang))


def voices(a: argparse.Namespace) -> None:
    from donglaotts.voices import REGION_VI
    from donglaotts.voices import voices as library

    n = 0
    for v in library():
        if (
            (a.gender and v["gender"] != a.gender)
            or (a.region and v["region"] != a.region)
            or (a.lang and v["lang"] != a.lang)
        ):
            continue
        n += 1
        print(
            f"{v['id']:<18} {v['name']:<18} {v['gender']:<7} {v['lang']:<3} {REGION_VI[v['region']] if v['region'] else '-'}"
        )
    print(f'{n} voice(s). Use the id: donglaotts say "Xin chào" --voice <id>', file=sys.stderr)


class _QuietAccess(logging.Filter):
    """Keep routine web-UI traffic out of the access log: the /api/system poll and successful (200/304) /static/ files.
    Errors (404, 500, ...) and every other request are still logged."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        path, status = (str(args[2]).split("?", 1)[0], args[4]) if len(args) >= 5 else ("", 0)
        if path == "/api/system" and status == 200:
            return False
        return not (path.startswith("/static/") and status in (200, 304))


def serve(a: argparse.Namespace) -> None:
    import uvicorn

    from donglaotts.serve.app import create_app

    logging.basicConfig(level=logging.INFO)
    if a.host not in ("127.0.0.1", "localhost") and not (a.api_key or os.environ.get("DONGLAOTTS_API_KEY")):
        print("warning: listening on a public interface without --api-key: anyone can use the server", file=sys.stderr)
    application = create_app(
        a.weights,
        [v.strip() for v in a.variants.split(",") if v.strip()],
        a.device,
        a.voices_dir,
        a.api_key,
        a.max_chars,
        preload=a.preload,
        outputs_dir=a.outputs_dir,
        lexicon=a.lexicon,
        max_outputs=a.max_outputs,
        audiosr=a.audiosr,
    )

    logging.getLogger("uvicorn.access").addFilter(_QuietAccess())
    uvicorn.run(application, host=a.host, port=a.port, log_level="info")


def download(a: argparse.Namespace) -> None:
    from donglaotts.hub import download_release

    path = download_release(a.repo, a.out, a.formats.split(","), a.variants.split(","), a.revision)
    print(f"downloaded to {path}")


def train(a: argparse.Namespace) -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from donglaotts.training.train import main as train_main

    train_main(str(a.config))


def _fail(msg: str) -> None:
    print(f"donglaotts: error: {msg}", file=sys.stderr)
    raise SystemExit(2)


_EXTRAS = {
    "torch": "torch", "torchaudio": "torch", "safetensors": "torch", "pydantic": "torch", "yaml": "torch",
    "fastapi": "serve", "uvicorn": "serve", "multipart": "serve", "onnx": "export", "onnxruntime": "onnx",
    "transformers": "data", "typer": "data", "sphn": "data", "tqdm": "data",
}  # fmt: skip


def _hint(exc: ModuleNotFoundError) -> str | None:
    extra = _EXTRAS.get((exc.name or "").split(".")[0])
    if extra is None:
        return None
    return f'missing package \'{exc.name}\': install the extra with  pip install "donglaotts[{extra}]"  (or: uv pip install "donglaotts[{extra}]")'


_DATA_COMMANDS = [
    ("align", "donglaotts.data.align", "Add word timestamps to a (audio, transcript) manifest by CTC forced alignment."),
    ("pack", "donglaotts.data.pack", "Encode an aligned manifest into the packed latent store used for training."),
    ("phonemize", "donglaotts.data.phonemize", "Precompute the phoneme tables of the packed train manifest and the validation manifest."),
    ("speaker-emb", "donglaottsv2.speaker_table", "v2: precompute the speaker embeddings of the train and validation manifests."),
    ("export", "donglaotts.export", "Training checkpoints -> release directory (safetensors fp32/bf16, .pt, config, codec)."),
    ("export-onnx", "donglaotts.onnx.export", "Release student/teacher -> ONNX graphs for CPU inference (needs the export extra)."),
]  # fmt: skip


def _run_data_command(name: str, args: list[str]) -> None:
    """The data / export tools are typer commands; typer is only imported (and only needed) when one of them runs."""
    import importlib

    module = next(m for n, m, _ in _DATA_COMMANDS if n == name)
    import typer

    app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
    app.command(name)(importlib.import_module(module).main)
    app(args=args, prog_name=f"donglaotts {name}")  # one-command app: typer takes the arguments without the name


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if argv and argv[0] in {n for n, _, _ in _DATA_COMMANDS}:
            _run_data_command(argv[0], argv[1:])
            return
        a = _build_parser().parse_args(argv)
        a.func(a)
    except ModuleNotFoundError as exc:
        msg = _hint(exc)
        if msg is None:
            raise
        print(msg, file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
