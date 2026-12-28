"""Helpers for the training entrypoint: compilation, lr schedule, samples."""

import json
import logging
import math
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import soundfile
import torch

from donglaotts.audio import fade_in
from donglaotts.codec import DongLaoCodec
from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.modules.attention import StreamingMultiheadAttention
from donglaotts.training.args import TrainArgs
from donglaotts.training.checkpointing import EMA
from donglaotts.training.dataloader.manifest import LazyEntries
from donglaotts.training.modules.model import TrainableTTS
from donglaotts.training.modules.muon import MuonWithAuxAdam

logger = logging.getLogger("train")

LOG_FORMAT = "[%(asctime)s %(levelname)s %(name)s] %(message)s"
LOG_DATEFMT = "%d-%m %H:%M:%S"


def setup_logging(level: int = logging.INFO):
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATEFMT)


def add_file_logging(run_dir: Path, rank: int = 0) -> Path:
    """Log to run_dir/train.log (appended across restarts), next to the checkpoints.

    `scripts/train.sh` already redirects stdout+stderr (logs, warnings, tracebacks) into that same file
    and sets DONGLAOTTS_LOG_REDIRECTED, in which case no second handler is added.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / ("train.log" if rank == 0 else f"train_rank{rank}.log")
    if os.environ.get("DONGLAOTTS_LOG_REDIRECTED") != "1":
        handler = logging.FileHandler(path)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
        logging.getLogger().addHandler(handler)
    return path


class ProgressLog:
    """Append-only jsonl of training events in the run dir, continued across restarts."""

    def __init__(self, path: Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled

    def log(
        self,
        event: str,
        step: int,
        metrics: dict[str, Any] | None = None,
        **fields: str | float | None,
    ):
        if not self.enabled:
            return
        record = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S%z"),
            "type": event,
            "step": step,
            **fields,
        }
        if metrics is not None:
            record["metrics"] = metrics
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def git_commit() -> str | None:
    """HEAD's short sha, suffixed "-dirty" when the tree has uncommitted changes."""

    def run(*cmd: str) -> str | None:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    sha = run("git", "rev-parse", "--short", "HEAD")
    if sha is None:
        return None
    dirty = run("git", "status", "--porcelain")
    return sha.strip() + ("-dirty" if dirty else "")


def _compile_models(model: TrainableTTS, codec: DongLaoCodec):
    """Per-layer compilation: whole-module compile trips dynamo on the
    streaming-state plumbing, individual layers and the flow head are clean.
    In-place .compile() (not torch.compile(module)) so state_dict keys stay
    free of _orig_mod. prefixes and checkpoints load in uncompiled code.
    The frozen codec encoder runs under no_grad outside the DDP module, so
    compiling it is safe on any GPU count."""

    def _compile_backbone(fl: FlowLMModel):
        for layer in fl.transformer.layers:
            layer.compile(dynamic=True)

    _compile_backbone(model.flow_lm)
    model.flow_lm.flow_net.compile(dynamic=True)
    if model.distill_teacher is not None:
        _compile_backbone(model.distill_teacher)
    codec.encoder.compile(dynamic=True)


def lr_at(step: int, args: TrainArgs) -> float:
    lr = args.optim.lr
    if step < args.optim.warmup_steps:
        return lr * (step + 1) / args.optim.warmup_steps
    if args.optim.schedule == "cosine":
        progress = (step - args.optim.warmup_steps) / max(1, args.max_steps - args.optim.warmup_steps)
        floor = lr * args.optim.lr_min_ratio
        return floor + 0.5 * (lr - floor) * (1 + math.cos(math.pi * min(1.0, progress)))
    return lr


@torch.no_grad()
def build_sample_voices(
    codec: DongLaoCodec,
    args: TrainArgs,
    run_dir: Path,
    device: torch.device,
    speaker: bool = False,
) -> list[torch.Tensor]:
    """Voice prompts for the periodic samples: the first `sample_num_voices` distinct speakers of
    valid_jsonl (held out of training), `sample_prompt_sec` s each cut at a word boundary, encoded
    the way inference encodes a reference clip. The reference audio is saved once. With `speaker` (v2 models) each voice
    is packed with the speaker embedding of the same clip (<assets_dir>/speaker_encoder)."""
    from donglaotts.training.dataloader.audio import _load_window

    voices: list[torch.Tensor] = []
    if not (args.sample_sentences and args.data.valid_jsonl and args.sample_num_voices > 0):
        return voices
    encoder = None
    if speaker:
        from donglaottsv2.speaker import embed_wav, load_speaker_encoder
        from donglaottsv2.voice import pack_voice

        encoder = load_speaker_encoder(Path(args.assets_dir) / "speaker_encoder", device)
    out_dir = run_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with open(args.data.valid_jsonl) as f:
        for line in f:
            d = json.loads(line)
            if d.get("speaker", d["path"]) in seen:
                continue
            seen.add(d.get("speaker", d["path"]))
            ends = [w["end"] for w in d.get("words") or [] if w.get("end") is not None]
            ok = [e for e in ends if 1.5 <= e <= args.sample_prompt_sec]
            sec = max(ok) + 0.15 if ok else min(args.sample_prompt_sec, d["duration"])
            wav = _load_window(d["path"], float(d.get("start", 0.0)), sec, codec.sample_rate)
            n = len(wav) - len(wav) % codec.frame_size
            audio = torch.from_numpy(wav[:n])[None, None].to(device)
            latents = codec.encode_to_latent(audio)[0].float()
            if encoder is not None:
                emb = embed_wav(encoder, torch.from_numpy(wav), codec.sample_rate)
                latents = torch.from_numpy(pack_voice(emb.cpu().numpy(), latents.cpu().numpy())).to(device)
            voices.append(latents)
            soundfile.write(str(out_dir / f"ref_v{len(voices) - 1}.wav"), wav[:n], codec.sample_rate)
            if len(voices) >= args.sample_num_voices:
                break
    return voices


@torch.no_grad()
def write_samples(
    model: TrainableTTS,
    codec: DongLaoCodec,
    tokenize: Callable[[str], list[int]],
    args: TrainArgs,
    run_dir: Path,
    step: int,
    voices: list[torch.Tensor],
    device: torch.device,
    ema: "EMA | None" = None,
) -> dict[str, float]:
    """Synthesise sample_sentences x voices (EMA weights when available), one wav per EOS threshold.

    Files: run_dir/samples/v<voice>_s<sentence>_eos<thr>.wav, overwritten each time; log.txt names the step. Returns the generated
    seconds per file (0 when the threshold never fired) for progress.jsonl."""
    from donglaotts.training.checkpointing import ema_weights

    out_dir = run_dir / "samples"
    out_dir.mkdir(exist_ok=True)
    thresholds = sorted(args.sample_eos_thresholds) or [4.0]
    sentences = args.sample_sentences
    rows = [(v, s) for v in range(len(voices)) for s in range(len(sentences))]
    tokens = [torch.tensor(tokenize(sentences[s]), dtype=torch.long) for _, s in rows]
    max_frames = int(args.sample_max_sec * codec.frame_rate)
    stats: dict[str, float] = {}
    was_training = model.training
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        with ema_weights(model, ema if args.sample_use_ema else None):
            trace: list[torch.Tensor] = []
            # The highest threshold ends the loop; lower ones cut earlier from the same trace.
            outs = model.generate(
                tokens,
                [voices[v] for v, _ in rows],
                max_frames=max_frames,
                temp=args.sample_temp,
                cfg_coef=args.sample_cfg_coef,
                eos_threshold=thresholds[-1],
                eos_trace=trace,
            )
    logits = torch.stack(trace, dim=1).cpu() if trace else torch.zeros(len(rows), 0)
    for i, (v, s) in enumerate(rows):
        full = outs[i]
        for thr in thresholds:
            hit = (logits[i] > thr).nonzero()
            cut = int(hit[0]) if hit.numel() else None
            frames = full.shape[0] if cut is None else min(cut, full.shape[0])
            key = f"v{v}_s{s}_eos{thr:+g}"
            stats[key] = frames / codec.frame_rate if cut is not None else 0.0
            if frames < 8:  # too short to be a sentence
                (out_dir / f"{key}.wav").unlink(missing_ok=True)  # never leave a stale step's file
                continue
            audio = codec.decode_from_latent(full[None, :frames].to(device))[0, 0]
            audio = fade_in(audio.float(), codec.sample_rate, 20.0)
            soundfile.write(str(out_dir / f"{key}.wav"), audio.cpu().numpy(), codec.sample_rate)
    model.train(was_training)
    lines = [
        f"step: {step}",
        f"time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"weights: {'EMA' if ema is not None and args.sample_use_ema else 'raw'}",
        f"temp {args.sample_temp}, cfg {args.sample_cfg_coef}, eos thresholds {thresholds}",
        "files (overwritten at every sample step; ref_v*.wav are the voice prompts):",
    ] + [
        f"  {k}.wav  length at EOS: {x:.2f}s" + ("" if x * 12.5 >= 8 else " (too short, no wav written)")
        if x > 0
        else f"  {k}.wav  EOS never fired (full {args.sample_max_sec:g}s cap)"
        for k, x in stats.items()
    ]
    (out_dir / "log.txt").write_text("\n".join(lines) + "\n")
    fired = sum(1 for k, x in stats.items() if x > 0)
    logger.info(
        f"wrote samples at step {step} ({len(rows)} utterances x {len(thresholds)} EOS thresholds; "
        f"EOS fired in {fired}/{len(stats)}) -> {out_dir}"
    )
    return stats


def check_pack(args: TrainArgs, codec: DongLaoCodec) -> None:
    """The packed store must come from this codec's encoder (a different encoder = a different latent space)."""
    train_path = Path(args.data.train_jsonl)
    meta_path = train_path.with_suffix(".meta.json")
    if not meta_path.exists() or not json.loads(meta_path.read_text()).get("pack"):
        raise SystemExit(
            f"{train_path} is not a packed manifest ({meta_path.name} missing): build it with `donglaotts pack`"
        )
    meta = json.loads(meta_path.read_text())
    if meta.get("codec_encoder_hash") != codec.encoder_hash():
        raise SystemExit(f"{train_path} was packed with a different codec encoder: re-run `donglaotts pack`")
    if int(meta.get("latent_dim", 64)) != codec.latent_dim:
        raise SystemExit(f"{train_path} has latent_dim {meta.get('latent_dim')}, the codec has {codec.latent_dim}")


def build_optimizer(model: TrainableTTS, args: TrainArgs, device: torch.device, rank: int) -> torch.optim.Optimizer:
    # No decay on the text table: rows of tokens the data never contains get no gradient, so
    # decay alone would shrink them to zero and the model could no longer say those words.
    table = model.flow_lm.conditioner.embed.weight
    no_decay_ids = {id(table)}
    if args.optim.type == "adamw":
        params = [p for p in model.parameters() if p.requires_grad and id(p) not in no_decay_ids]
        no_decay = [table] if table.requires_grad else []
        return torch.optim.AdamW(
            [
                g
                for g in (
                    {"params": params},
                    {"params": no_decay, "weight_decay": 0.0},
                )
                if g["params"]
            ],
            lr=args.optim.lr,
            betas=args.optim.betas,
            eps=args.optim.eps,
            weight_decay=args.optim.weight_decay,
            fused=device.type == "cuda",
        )
    assert args.optim.type == "muon", args.optim.type
    # Muon on the backbone's 2D weights; fused weights are orthogonalized per logical block
    # (q, k and v of the attention projection, the chunks of an adaLN modulation). AdamW for
    # embeddings, gains, 1D params and (unless muon_head) the sampler head.
    blocks: dict[tuple[int, ...], list[torch.Tensor]] = {}

    def add(p: torch.Tensor, sizes: tuple[int, ...] = ()) -> None:
        if p.ndim == 2 and p.requires_grad:
            if sizes not in blocks:
                blocks[sizes] = []
            blocks[sizes].append(p)

    for layer in model.flow_lm.transformer.layers:
        fused: dict[int, tuple[int, ...]] = {}
        for module in layer.modules():
            if isinstance(module, StreamingMultiheadAttention):
                kv_dim = (module.in_proj.weight.size(0) - module.attn_dim) // 2
                fused[id(module.in_proj.weight)] = (module.attn_dim, kv_dim, kv_dim)
        for p in layer.parameters():
            add(p, fused.get(id(p), ()))
    if args.optim.muon_head:
        for p in model.flow_lm.flow_net.parameters():
            if p.ndim == 2 and p.size(0) in (2 * p.size(1), 3 * p.size(1)):
                add(p, (p.size(1),) * (p.size(0) // p.size(1)))  # adaLN shift/scale(/gate) chunks
            else:
                add(p)
    muon_params = {id(p) for ps in blocks.values() for p in ps}
    spk_params = []
    if args.optim.spk_lr_mult != 1.0:
        named = model.flow_lm.flow_net.named_parameters()
        spk_params = [
            p for n, p in named if n.startswith(("spk_mod.", "spk_final.")) and p.requires_grad and id(p) not in muon_params
        ]
    skip = muon_params | {id(p) for p in spk_params}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in skip and id(p) not in no_decay_ids]
    muon_scale = 1.0 if args.optim.muon_rms_match else args.optim.muon_lr / args.optim.lr
    # Decoupled decay multiplies by (1 - lr * wd) per step; at muon_lr the same wd would
    # decay muon_scale times faster, so rescale it to the AdamW per-step decay.
    groups: list[dict[str, Any]] = [
        {
            "params": ps,
            "use_muon": True,
            "lr_scale": muon_scale,
            "weight_decay": args.optim.weight_decay / muon_scale,
            "momentum": args.optim.muon_momentum,
            "split_sizes": list(sizes) or None,
            "rms_match": args.optim.muon_rms_match,
            "polar_steps": args.optim.muon_polar_steps,
        }
        for sizes, ps in blocks.items()
    ]
    groups.append(
        {
            "params": rest,
            "lr_scale": 1.0,
            "betas": args.optim.betas,
            "eps": args.optim.eps,
            "weight_decay": args.optim.weight_decay,
        }
    )
    groups.append(
        {
            "params": spk_params,
            "lr_scale": args.optim.spk_lr_mult,
            "betas": args.optim.betas,
            "eps": args.optim.eps,
            "weight_decay": 0.0,
        }
    )
    groups.append(
        {
            "params": [table] if table.requires_grad else [],
            "lr_scale": 1.0,
            "betas": args.optim.betas,
            "eps": args.optim.eps,
            "weight_decay": 0.0,
        }
    )
    groups = [g for g in groups if g["params"]]
    if rank == 0:
        n_split = sum(len(ps) for sizes, ps in blocks.items() if sizes)
        logger.info(
            f"muon on {sum(p.numel() for ps in blocks.values() for p in ps) / 1e6:.1f}M params "
            f"({n_split} fused weights orthogonalized per block), adamw on the rest"
        )
    return MuonWithAuxAdam(groups)


def check_manifest_sizes(args: TrainArgs, world_size: int) -> None:
    """Fail at startup, not at the first batch or validation step, when a loader shard is too
    small to ever fill a batch: train_jsonl is split over world_size x loader_procs loaders that
    each need num_bucket_batches x batch_size entries, valid_jsonl over world_size ranks that
    each need batch_size."""
    procs = max(1, args.data.loader_procs)
    checks = [
        (
            "train_jsonl",
            args.data.train_jsonl,
            world_size * procs,
            max(1, args.data.num_bucket_batches) * args.batch_size,
            f"{world_size} rank(s) x {procs} data.loader_procs",
            (f"data.num_bucket_batches {args.data.num_bucket_batches} x batch_size {args.batch_size}"),
        ),
        (
            "valid_jsonl",
            args.data.valid_jsonl,
            world_size,
            args.batch_size,
            f"{world_size} rank(s)",
            "batch_size",
        ),
    ]
    for name, path, shards, need, split, needs in checks:
        if not path:
            continue
        n = len(LazyEntries(path, 0, 1))
        if n // shards < need:
            raise SystemExit(
                f"{name} has {n} entries, split into {shards} shards ({split}) of about "
                f"{n // shards}, but each shard needs {need} ({needs}) for its first batch.\n"
                "Lower data.num_bucket_batches (1 disables length bucketing), data.loader_procs "
                "or batch_size, or use a larger manifest."
            )


def rss_gib(pid: int) -> float:
    """Resident memory of a process in GiB, 0 where /proc is missing or the process is gone."""
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except OSError:
        return 0.0


@torch.no_grad()
def apply_latent_stats(model: TrainableTTS, args: TrainArgs, device: torch.device) -> None:
    """Set emb_mean/emb_std to the exact statistics of the precomputed training latents (a seeded
    sample of utterances), cached next to the manifest. Fresh runs only."""
    import random

    manifest = Path(args.data.train_jsonl)
    ldim = int(json.loads(manifest.with_suffix(".meta.json").read_text()).get("latent_dim", 64))
    cache = manifest.with_name(manifest.stem + ".latent_stats.json")
    if cache.exists() and cache.stat().st_mtime >= manifest.stat().st_mtime:
        stats = json.loads(cache.read_text())
    else:
        import numpy as np

        from .dataloader.manifest import LazyEntries

        entries = LazyEntries(str(manifest), 0, 1)  # lazy: the manifest can be tens of GB
        pick = random.Random(0).sample(range(len(entries)), min(args.data.latent_stats_utterances, len(entries)))
        rows = sorted(
            (json.loads(entries[i]) for i in pick), key=lambda d: (int(d["pack"]), d["lat"][0])
        )  # near-sequential reads
        chunks = []
        for d in rows:
            off, n = d["lat"]
            mm = np.memmap(manifest.parent / "pack" / f"{d['pack']:05d}.lat.bin", dtype=np.float32, mode="r")
            chunks.append(torch.from_numpy(np.array(mm.reshape(-1, ldim)[off : off + n])))
        x = torch.cat(chunks)
        stats = {
            "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(),
            "frames": int(x.shape[0]),
            "utterances": len(chunks),
        }
        cache.write_text(json.dumps(stats))
    fl = model.flow_lm
    fl.emb_mean.copy_(torch.tensor(stats["mean"], device=fl.emb_mean.device))
    fl.emb_std.copy_(torch.tensor(stats["std"], device=fl.emb_std.device))
    logger.info(
        f"latent stats from {stats['frames']} frames: |mean| {max(map(abs, stats['mean'])):.2f} max, "
        f"std in [{min(stats['std']):.2f}, {max(stats['std']):.2f}]"
    )
