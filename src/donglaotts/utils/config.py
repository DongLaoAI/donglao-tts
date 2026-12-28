"""Model configuration: the YAML files in `donglaotts/config/` (and the `config.yaml` shipped next to released weights)."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

CONFIGS_DIR = Path(__file__).parent.parent / "config"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FlowConfig(StrictModel):
    """The per-frame sampler head: an AdaLN MLP trained with Lagrangian Self Distillation (LSD)."""

    dim: int
    depth: int
    speaker_dim: int = 0  # > 0: DongLao-TTS v2, a speaker embedding conditions the head (AdaLN) and the backbone prefix
    # True: v2 since 1.2.0. Separator tokens close the speaker token, the voice prompt and the text, and the previous latent
    # frame enters the flow head as a token of its own.
    prev_latent: bool = False


class FlowLMTransformerConfig(StrictModel):
    hidden_scale: int
    max_period: int
    d_model: int
    num_heads: int
    num_layers: int
    attn_dim: int | None = None  # width of queries and of the attention output; d_model when None
    num_kv_heads: int | None = None  # key/value heads; num_heads when None
    dim_feedforward: int | None = None  # d_model * hidden_scale when None
    activation: str = "gelu_exact"  # "gelu_exact" (erf) or "gelu_tanh"


class LookupTable(StrictModel):
    """Phoneme embedding table: one row per symbol of the phoneme vocabulary (+ 1 padding row)."""

    dim: int
    n_bins: int
    tokenizer: str = "phoneme"
    tokenizer_path: str  # relative paths are resolved against the assets directory


class ConditionersConfig(StrictModel):
    """Global conditions summed onto every audio-frame embedding of the backbone."""

    duration_delta: bool = False
    duration_delta_dim: int = 128
    duration_delta_scale: float = 1000.0
    duration_delta_max_period: float = 10000.0


class FlowLMConfig(StrictModel):
    dtype: str
    flow: FlowConfig
    transformer: FlowLMTransformerConfig
    z_dim: int | None = None  # backbone output width fed to the heads (a bias-free projection when set)
    lookup_table: LookupTable
    insert_bos_before_voice: bool = True
    time_norm: str = "rms"  # normalisation of the flow head's time embedding: "rms" or "var"
    conditioners: ConditionersConfig = ConditionersConfig()


class CodecConfig(StrictModel):
    """The frozen audio codec (latents the language model reads and writes)."""

    type: str = "donglaodec"
    path: str  # relative paths are resolved against the assets directory
    latent_dim: int = 64
    sample_rate: int = 24000
    frame_rate: float = 12.5


class Config(StrictModel):
    flow_lm: FlowLMConfig
    codec: CodecConfig
    default_temperature: float = 0.7
    default_eos_threshold: float = -4.0
    default_cfg_coef: float = 1.0  # classifier-free guidance used at inference (the student has it baked in: 1.0)


def _resolve(path: str, assets_dir: Path | None) -> str:
    p = Path(path)
    if p.is_absolute() or assets_dir is None:
        return path
    return str(Path(assets_dir) / p)


def load_config(yaml_path: str | Path, assets_dir: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Read a model config. `overrides` are dotted-path edits ({"flow_lm.transformer.num_layers": 12});
    `assets_dir` is where relative `codec.path` / `lookup_table.tokenizer_path` live (e.g. `weights/v1`)."""
    path = Path(yaml_path)
    if not path.exists() and path.parts[:1] == ("v2",):  # built-in v2 configs: v2/teacher.yaml, v2/student.yaml
        path = CONFIGS_DIR.parent.parent / "donglaottsv2" / "config" / Path(*path.parts[1:])
    if not path.exists() and (CONFIGS_DIR / path).exists():
        path = CONFIGS_DIR / path
    if not path.exists():
        raise FileNotFoundError(
            f"model config not found: {yaml_path} (built-in: {[p.name for p in CONFIGS_DIR.glob('*.yaml')]})"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, leaf = dotted.split(".")
        for key in parents:
            if key not in node:
                raise KeyError(f"{path} has no section {key!r} (from override {dotted!r})")
            node = node[key]
        node[leaf] = value
    config = Config(**raw)
    assets = Path(assets_dir) if assets_dir is not None else None
    config.codec.path = _resolve(config.codec.path, assets)
    config.flow_lm.lookup_table.tokenizer_path = _resolve(config.flow_lm.lookup_table.tokenizer_path, assets)
    return config
