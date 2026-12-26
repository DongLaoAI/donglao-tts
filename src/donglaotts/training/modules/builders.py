"""Builders: assemble the trainable model, the frozen codec and (for distillation runs) the frozen teacher."""

import copy
import logging
import math
from pathlib import Path

import safetensors.torch
import torch
from torch import nn

from donglaotts.codec import DongLaoCodec
from donglaotts.models.flow_lm import FlowLMModel
from donglaotts.modules.stateful_module import stamp_state_names
from donglaotts.utils.config import Config, load_config

from ..args import TrainArgs
from ..seeding import seed_student
from .model import TrainableTTS
from .samplers import LSD
from .utils import disable_grad, dit_init, gaussian_init

logger = logging.getLogger(__name__)


def load_model_config(path: str, overrides: dict, assets_dir: str | Path | None = None) -> Config:
    """A model config with dotted-path fields replaced (the 24-layer teacher is the 6-layer student with num_layers changed)."""
    return load_config(path, assets_dir=assets_dir, overrides=overrides)


def build_flow_lm(config: Config) -> FlowLMModel:
    cls = FlowLMModel
    if config.flow_lm.flow.speaker_dim:
        from donglaottsv2.model import FlowLMModelV2 as cls
    return cls.from_pydantic_config(config.flow_lm, latent_dim=config.codec.latent_dim)


def build_codec(config: Config, dtype: torch.dtype = torch.float32) -> DongLaoCodec:
    assert config.codec.type == "donglaodec", config.codec.type
    codec = DongLaoCodec.from_pretrained(config.codec.path, device="cpu", dtype=dtype).eval()
    assert codec.latent_dim == config.codec.latent_dim, (codec.latent_dim, config.codec.latent_dim)
    return codec


def load_flow_lm_state(path: str | Path, use_ema: bool) -> dict[str, torch.Tensor]:
    """FlowLM tensors (without the "flow_lm." prefix) from a training checkpoint (.pt) or a released
    model.safetensors. With use_ema the checkpoint's EMA shadow overrides the raw weights it tracks."""
    path = Path(path)
    if path.suffix == ".safetensors":
        state = safetensors.torch.load_file(str(path))
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = dict(payload.get("model", payload))
        if use_ema and payload.get("ema"):
            state.update(payload["ema"])
    return {k.removeprefix("flow_lm."): v for k, v in state.items() if k.startswith("flow_lm.")}


def attach_distillation(model: TrainableTTS, flow_lm: FlowLMModel, args: TrainArgs):
    """Give `model` a frozen teacher and freeze what distillation must not move.

    The teacher is a separately trained (deeper) model of the same width, so the per-frame head and every
    non-backbone tensor transfer to the student unchanged; the student's backbone regresses onto the teacher's
    classifier-free-guided backbone output (`distill_cfg_coef`), which is how guidance gets baked in."""
    if args.text_dropout or args.voice_dropout:
        # The teacher's targets are always fully conditioned, and a distilled student is sampled at cfg 1 with no
        # null branch: dropping the student's conditioning asks it to predict the conditioned target from a null input.
        logger.warning(
            "distillation with text_dropout=%s voice_dropout=%s: set both to 0", args.text_dropout, args.voice_dropout
        )
    if not args.distill_teacher_config:
        raise ValueError("distillation needs distill_teacher_config / distill_teacher_weights")
    t_args = copy.deepcopy(args)
    t_args.model_config = args.distill_teacher_config
    t_args.model_overrides = args.distill_teacher_overrides
    t_args.distill_cfg_coef = 0.0
    teacher = build_models(t_args)[0].flow_lm
    teacher.load_state_dict(load_flow_lm_state(args.distill_teacher_weights, args.distill_teacher_use_ema), strict=True)
    teacher = teacher.eval()
    seeded, kept = seed_student(teacher.state_dict(), flow_lm.state_dict())
    if args.student_init_from:
        src = load_flow_lm_state(args.student_init_from, args.init_from_use_ema)
        src = {k: v for k, v in src.items() if not k.startswith(("flow_net.", "out_eos."))}
        seeded.update(
            {k: v for k, v in src.items() if k in flow_lm.state_dict() and flow_lm.state_dict()[k].shape == v.shape}
        )
        logger.info(f"student backbone seeded from {args.student_init_from}")
    flow_lm.load_state_dict(seeded, strict=False)
    logger.info(
        f"depth distillation: teacher={args.distill_teacher_config}, seeded {len(seeded)} tensors, kept teacher layers {kept}"
    )
    disable_grad(teacher)
    stamp_state_names(teacher)
    # nn.Module.__setattr__ would register the teacher as a submodule, pulling it into state_dict() and DDP's broadcast.
    model.__dict__["distill_teacher"] = teacher
    # Only the backbone (and conditioning) learn; the per-frame heads keep the teacher's weights so single-pass
    # generation stays calibrated.
    disable_grad(flow_lm.flow_net)
    disable_grad(flow_lm.out_eos)
    disable_grad(model.flow)  # the LSD objective never runs in distill mode


def build_models(args: TrainArgs) -> tuple[TrainableTTS, DongLaoCodec, Config]:
    """Build (trainable model, frozen codec, config) from a model config."""
    config = load_model_config(args.model_config, args.model_overrides, args.assets_dir)
    flow_lm = build_flow_lm(config)
    flow = LSD(**args.lsd)
    codec = build_codec(config)
    gaussian_init(flow_lm.transformer)
    gaussian_init(flow_lm.input_linear)
    gaussian_init(flow_lm.conditioner)
    nn.init.trunc_normal_(flow_lm.voice_proj_weight, std=1 / math.sqrt(config.codec.latent_dim))
    dit_init(flow_lm.flow_net)
    if config.flow_lm.flow.speaker_dim:  # v2: the head's speaker layers start at zero, the prefix token does not
        flow_lm.flow_net.zero_speaker_layers()
        gaussian_init(flow_lm.lm_speaker_proj)
    disable_grad(codec)
    model = TrainableTTS(flow_lm, flow, args)
    if args.distill_cfg_coef > 0:
        attach_distillation(model, flow_lm, args)
    return model, codec, config
