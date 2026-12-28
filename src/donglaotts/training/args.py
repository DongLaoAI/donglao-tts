"""Training configuration: one dataclass tree, loaded from the YAML files in `configs/train/`."""

import dataclasses
import typing as tp
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataArgs:
    train_jsonl: str = ""  # packed manifest (output of `donglaotts pack`)
    valid_jsonl: str = ""  # audio manifest with word alignments (held-out rows written by `donglaotts pack`)
    phones: str = ""  # prefix of the phoneme tables of train_jsonl (`donglaotts phonemize`), row-aligned
    valid_phones: str = ""
    # v2 only: prefix of the speaker-embedding tables of train_jsonl / valid_jsonl (`donglaotts speaker-emb`), row-aligned
    speaker_emb: str = ""
    valid_speaker_emb: str = ""
    max_duration_sec: float = 30.0  # utterances are cropped to this length
    # Voice prompt: eligible cuts are word boundaries ending inside the first max_voice_prompt_sec seconds, drawn
    # uniformly; the prompt is the utterance start up to the cut, so prompts vary in length. <= 0 = any boundary.
    max_voice_prompt_sec: float = 5.0
    # Robustness augmentations: trim a uniform 0..N s off the end of every voice prompt (prompts cut mid-word at
    # inference stay in distribution); drop the target text's final period with this probability. 0 disables.
    prompt_trim_max_sec: float = 0.5
    final_punct_dropout: float = 0.3
    shuffle: bool = True
    # Loader subprocesses per rank (each is GIL-bound at ~70-90 samples/s). Raise it if training waits on data.
    loader_procs: int = 3
    # Batches are drawn from a pool of this many batches sorted by row length; 1 = plain shuffled batches.
    num_bucket_batches: int = 5
    # 0 = global shuffle. N > 0 = BLOCK shuffle: pack files are shuffled, cut into windows of N files and rows are
    # shuffled inside a window only (each window is read from disk once). For stores larger than the page cache
    # on a spinning disk.
    shuffle_block_units: int = 0
    warm_window: bool = False  # block shuffle only: read a window's pack files sequentially into the page cache first
    # Set emb_mean/emb_std (latent normalisation) to the exact mean/std of the training latents (fresh runs only).
    latent_stats: bool = True
    latent_stats_utterances: int = 4000


@dataclass
class OptimArgs:
    lr: float = 2e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    max_norm: float = 1.0
    warmup_steps: int = 500
    schedule: str = "constant"  # "constant" or "cosine" (decays to lr * lr_min_ratio at max_steps)
    lr_min_ratio: float = 0.0
    # "muon": Newton-Schulz orthogonalised momentum on the backbone's 2D weights (the fused q/k/v projection as three
    # blocks), AdamW on everything else; or "adamw". muon_lr is the Muon step size; the schedule applies to both.
    type: str = "muon"
    muon_lr: float = 0.005
    muon_momentum: float = 0.95
    muon_head: bool = False  # also put the sampler head's 2D weights under Muon
    muon_rms_match: bool = False  # scale updates to AdamW's RMS (then muon_lr should equal lr)
    muon_polar_steps: int = 6  # Polar Express iterations
    spk_lr_mult: float = 1.0  # v2: learning-rate multiplier of the flow head's speaker layers (no weight decay when != 1)


@dataclass
class TrainArgs:
    data: DataArgs = field(default_factory=DataArgs)
    optim: OptimArgs = field(default_factory=OptimArgs)
    lsd: dict[str, Any] = field(default_factory=dict)  # kwargs of the LSD objective (training/modules/samplers.py)

    model_config: str = ""  # a model config: path, or a built-in name (teacher.yaml / student.yaml)
    model_overrides: dict[str, tp.Any] = field(default_factory=dict)  # dotted-path edits applied to model_config
    assets_dir: str = "weights/v1/pytorch"  # where the codec/ and phonemes.json referenced by the config live

    run_dir: Path = Path("runs/debug")
    batch_size: int = 8  # per GPU
    # Micro-batches accumulated per optimiser step. Quality needs an effective batch
    # (batch_size * grad_accum_steps * world_size) >= 64: small GPUs get there by accumulating.
    grad_accum_steps: int = 1
    max_steps: int = 100_000
    seed: int = 42

    flow_batch_multiplier: int = 1  # extra flow-loss samples per backbone position
    eos_loss_weight: float = 0.1
    text_dropout: float = 0.2  # CFG dropout of the text prefix (teacher; 0 for the student)
    voice_dropout: float = 0.2  # CFG dropout of the voice prefix
    # v2 with flow.prev_latent: noise s ~ U(0, head_prev_sigma_max) mixed into the previous frame the flow head reads, and
    # the chance of replacing it with zeros. At inference that frame is the model's own output, not clean audio.
    head_prev_drop: float = 0.15
    head_prev_sigma_max: float = 0.5
    stats_ema_steps: int = 0  # EMA of emb_mean/emb_std for this many first steps (0 = keep the loaded values)
    stats_ema_decay: float = 0.999

    log_freq: int = 20
    valid_freq: int = 2000
    compile: bool = True  # torch.compile the backbone layers, flow head and codec encoder in place
    num_valid_batches: int = 50
    valid_batch_size: int = 0  # 0 = min(batch_size, 16)

    # Rank 0 synthesises these sentences every sample_freq steps into run_dir/samples/ so a run can be judged by ear.
    sample_sentences: list[str] = field(
        default_factory=lambda: [
            "The quick brown fox jumps over the lazy dog.",
            "xin chào, đây là giọng nói đang được huấn luyện.",
        ]
    )
    sample_freq: int = 10000
    sample_temp: float = 0.7
    sample_cfg_coef: float = 1.0
    sample_num_voices: int = 2  # voice prompts = first distinct speakers of valid_jsonl (saved as samples/ref_v<i>.wav)
    sample_prompt_sec: float = 4.0
    sample_max_sec: float = 20.0
    # Each generation is also cut at the first frame whose EOS logit exceeds each threshold (one wav each).
    sample_eos_thresholds: list[float] = field(default_factory=lambda: [-4.0, -1.0])
    sample_use_ema: bool = True
    ckpt_freq: int = 2000
    num_ckpt_keep: int = 3
    ckpt_keep_every: int = 0  # also keep every checkpoint whose step is a multiple of this (0 = only the newest)
    ema_decay: float = 0.999  # EMA of the FlowLM weights; 0 disables

    # Depth distillation + classifier-free-guidance baking (the student). > 0 turns the run into distillation:
    # the student's backbone regresses onto the teacher's guided output z_null + coef * (z - z_null); the flow head and
    # EOS head stay frozen (copied from the teacher). The student then samples WITHOUT guidance.
    distill_cfg_coef: float = 0.0
    distill_teacher_config: str = ""
    distill_teacher_overrides: dict[str, tp.Any] = field(default_factory=dict)
    distill_teacher_weights: str = ""  # teacher checkpoint (.pt) or model.safetensors
    distill_teacher_use_ema: bool = True
    student_init_from: str = (
        ""  # optional: warm-start the student backbone from these weights instead of teacher layers
    )
    init_from_use_ema: bool = True

    def __post_init__(self):
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.num_ckpt_keep < 1:
            raise ValueError(f"num_ckpt_keep must be >= 1, got {self.num_ckpt_keep}")
        for name in ("valid_freq", "ckpt_freq", "log_freq"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.distill_cfg_coef > 0 and not (self.distill_teacher_config and self.distill_teacher_weights):
            raise ValueError("distillation needs distill_teacher_config and distill_teacher_weights")


def _from_dict(cls: type, data: dict[str, Any]):
    sub = {"data": DataArgs, "optim": OptimArgs}
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in data.items():
        if key not in fields:
            raise ValueError(f"Unknown config key {key!r} for {cls.__name__}")
        if key in sub:
            value = _from_dict(sub[key], value)
        elif key == "sample_eos_thresholds":
            value = [float(v) for v in value]
        elif key == "betas":
            value = tuple(float(v) for v in value)
        elif fields[key].type in (float, "float"):
            value = float(value)  # yaml parses "1e-5" as a string
        elif fields[key].type in (int, "int"):
            value = int(value)
        elif fields[key].type in (Path, "Path"):
            value = Path(value)
        kwargs[key] = value
    return cls(**kwargs)


def load_args(path: str | Path) -> TrainArgs:
    with open(path, encoding="utf-8") as f:
        return _from_dict(TrainArgs, yaml.safe_load(f))


def dump_args(args: TrainArgs) -> str:
    """The resolved config (defaults included) as yaml."""

    def plain(value: object) -> object:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value

    return yaml.safe_dump(plain(dataclasses.asdict(args)), sort_keys=False, allow_unicode=True)


def save_args(args: TrainArgs, path: str | Path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(dump_args(args))
