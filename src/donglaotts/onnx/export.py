"""Export the released student to ONNX (CPU inference, no PyTorch at run time).

    donglaotts export-onnx --weights weights/v1 --out weights/v1/onnx/student

Writes <out>/:
    prefix.onnx    (tokens, voice latents)            -> prefix embeddings [1, 1+Tv+T, d]      (bos_before_voice | voice projection | phoneme embeddings)
    lm_step.onnx   (prefix, latent, noise, past kv...) -> next latent [1, 64], EOS logit, present kv...
                   ONE graph for the prefill (prefix = the whole condition) and every later frame (prefix = empty): backbone with an explicit
                   KV cache, the 1-step LSD flow head (time condition folded to a constant) and the EOS head. Sampling noise is an input.
    lm_step_fast.onnx  (latent, noise, cos, sin, past kv...) -> same outputs: the one-frame step (static shapes, rope rows as inputs)
    encoder.onnx   (wave 24 kHz [1,1,N], N % 1920 == 0) -> voice latents [1, N/1920, 64]       (codec encoder, causal convs)
    decoder_stream.onnx (normalised latents [1,T,64], states...) -> wave [1,1,T*1920], new states...   STATEFUL streaming decoder (any T >= 1,
                   exact: its output equals the one-shot decode); the initial states are zeros of the shapes listed in config.json
    vocab.json, config.json, constants.npz (bos_emb, rope cos/sin tables)
Each graph is checked against the PyTorch model before the export finishes (max abs error printed; the export fails above the tolerance).
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from donglaotts.codec.streaming import StreamingDecoder

OPSET = 17


# ----------------------------------------------------------------------------- torch wrappers (explicit KV cache, batch 1)


class PrefixEmbed(nn.Module):
    def __init__(self, fl):
        super().__init__()
        self.fl = fl

    def forward(self, tokens: torch.Tensor, voice: torch.Tensor) -> torch.Tensor:
        t = self.fl.conditioner(tokens)  # [1, T, d]
        v = F.linear(voice, self.fl.voice_proj_weight)  # [1, Tv, d]
        return torch.cat([self.fl.bos_before_voice, v, t], dim=1)


def flow_head(fl, z: torch.Tensor, noise: torch.Tensor, tcond: torch.Tensor) -> torch.Tensor:
    """1-step LSD flow head with its constant time condition -> the next latent (x_0 + v(0, 1, x_0))."""
    head = fl.flow_net
    y_act = F.silu(head.cond_embed(z) + tcond)
    h = head.input_proj(noise)
    for block in head.res_blocks:
        h = block(h, y_act)
    return noise + head.final_layer(h, y_act)


def scaled_qkv(fl) -> nn.ParameterList:
    """in_proj weights with the attention scale 1/sqrt(head_dim) folded into the q rows (rope is linear, so scaling before it is exact).
    Both step graphs use this one set, so their weights are byte-identical and can share one weights file."""
    a = fl.transformer.layers[0].self_attn
    w = nn.ParameterList(
        [
            nn.Parameter(lay.self_attn.in_proj.weight.detach().clone(), requires_grad=False)
            for lay in fl.transformer.layers
        ]
    )
    with torch.no_grad():
        for t in w:
            t[: fl.dim] *= 1.0 / math.sqrt(a.dim_per_head)
    return w


class LMStep(nn.Module):
    """Backbone step with an explicit KV cache + EOS head + 1-step LSD flow head. Same maths as TrainableTTS.generate (cfg 1.0)."""

    def __init__(self, fl, qkv_w):
        super().__init__()
        self.fl = fl
        self.qkv_w = qkv_w
        tr = fl.transformer
        a = tr.layers[0].self_attn
        assert a.context is None and a.num_kv_heads == a.num_heads and a.attn_dim == a.embed_dim
        assert fl.z_proj is None
        for layer in tr.layers:
            assert isinstance(layer.layer_scale_1, nn.Identity), "layer_scale is not supported"
        self.n_layers, self.heads, self.hd = len(tr.layers), a.num_heads, a.dim_per_head
        d = self.hd
        self.register_buffer(
            "rope_freqs", torch.exp(torch.arange(d // 2, dtype=torch.float32) * (-math.log(tr.max_period) * 2 / d))
        )
        cond = fl.audio_condition(1)  # duration_delta 0: a constant [1, 1, d]
        self.register_buffer("audio_cond", torch.zeros(1, 1, fl.dim) if cond is None else cond.detach().float())
        with torch.no_grad():  # LSD with 1 step: s = 0, t = 1 -> the time condition is a constant
            net = fl.flow_net
            ts = (torch.zeros(1, 1), torch.ones(1, 1))
            self.register_buffer(
                "tcond",
                (sum(e(t) for e, t in zip(net.time_embed, ts, strict=True)) / net.num_time_conds).detach().float(),
            )

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, h, d = x.shape
        x = x.reshape(b, t, h, d // 2, 2)
        xr, xi = x[..., 0], x[..., 1]
        return torch.stack([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1).reshape(b, t, h, d)

    def forward(self, prefix: torch.Tensor, latent: torch.Tensor, noise: torch.Tensor, *past: torch.Tensor):
        fl = self.fl
        x = torch.cat([prefix, fl.input_linear(latent[:, None, :]) + self.audio_cond], dim=1)  # [1, Tq, d]
        tq = x.shape[1]
        tp = past[0].shape[2]
        pos = (torch.arange(tq) + tp).to(torch.float32)
        ang = pos[:, None] * self.rope_freqs[None]  # [Tq, d/2]
        cos, sin = ang.cos()[None, :, None, :], ang.sin()[None, :, None, :]
        kpos = torch.arange(tp + tq)
        qpos = torch.arange(tq) + tp
        bias = torch.where(kpos[None, :] <= qpos[:, None], 0.0, -1e9)[None, None]  # [1, 1, Tq, Tk]
        present = []
        for i, layer in enumerate(fl.transformer.layers):
            at = layer.self_attn
            q, k, v = F.linear(layer.norm1(x), self.qkv_w[i]).chunk(3, dim=-1)
            q = self._rope(q.reshape(1, tq, self.heads, self.hd), cos, sin).transpose(1, 2)
            k = self._rope(k.reshape(1, tq, self.heads, self.hd), cos, sin).transpose(1, 2)
            v = v.reshape(1, tq, self.heads, self.hd).transpose(1, 2)
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            present += [k, v]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) + bias, dim=-1)
            att = torch.matmul(att, v).transpose(1, 2).reshape(1, tq, self.heads * self.hd)
            x = x + at.out_proj(att)
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x)), approximate=layer.gelu_approx))
        z = fl.out_norm(x[:, -1])  # [1, d]
        eos = fl.out_eos(z)[:, 0]  # [1]
        return (self.head(z, noise), eos, *present)

    def head(self, z: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return flow_head(self.fl, z, noise, self.tcond)


class LMStepFast(nn.Module):
    """Same maths as LMStep for ONE new frame (Tq = 1, no prefix) with static shapes: ~3x fewer graph nodes. RoPE comes from two input
    rows (cos, sin of the position, interleaved to the head width; the runtime builds the table), the attention scale 1/sqrt(d) is folded
    into the query weights (rope is linear), no mask is needed (the single query sees the whole cache)."""

    def __init__(self, fl, qkv_w):
        super().__init__()
        self.fl = fl
        a = fl.transformer.layers[0].self_attn
        self.heads, self.hd, self.n_layers = a.num_heads, a.dim_per_head, len(fl.transformer.layers)
        ref = LMStep(fl, qkv_w)
        self.qkv_w = qkv_w
        self.register_buffer("audio_cond", ref.audio_cond.view(1, -1).clone())
        self.register_buffer("tcond", ref.tcond.view(1, -1).clone())
        self.register_buffer(
            "perm", torch.arange(self.hd).view(-1, 2).flip(1).reshape(-1)
        )  # swap the two members of every rope pair

    def forward(
        self, latent: torch.Tensor, noise: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *past: torch.Tensor
    ):
        fl, H, D = self.fl, self.heads, self.hd
        x = fl.input_linear(latent) + self.audio_cond  # [1, d]
        present = []
        for i, layer in enumerate(fl.transformer.layers):
            at = layer.self_attn
            q, k, v = F.linear(layer.norm1(x), self.qkv_w[i]).chunk(3, dim=-1)
            q = q.reshape(1, H, 1, D)
            k = k.reshape(1, H, 1, D)
            q = q * cos + q[..., self.perm] * sin
            k = k * cos + k[..., self.perm] * sin
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v.reshape(1, H, 1, D)], dim=2)
            present += [k, v]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
            x = x + at.out_proj(torch.matmul(att, v).reshape(1, H * D))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x)), approximate=layer.gelu_approx))
        z = fl.out_norm(x)
        eos = fl.out_eos(z)[:, 0]
        return (self.head(z, noise), eos, *present)

    head = LMStep.head


class LMStepBatch(nn.Module):
    """Backbone step for a BATCH of rows: the maths of LMStep / LMStepFast with the row-dependent parts passed in, so rows of different
    prompt length share one graph. `prefix` [B, Tp, d] (Tp = 0 while stepping) is LEFT-padded per row; `cos`/`sin` [B, 1, Tq, D] are the
    interleaved rope rows of every query (positions start at 0 on the first real token of each row) and `bias` [B, 1, Tq, Tk] masks the
    padded keys (0 = visible, -1e9 = hidden) and, in the prefill, the future. One graph serves the prefill (Tq = Tp + 1) and the steps (Tq = 1)."""

    def __init__(self, fl, qkv_w):
        super().__init__()
        self.fl = fl
        a = fl.transformer.layers[0].self_attn
        self.heads, self.hd, self.n_layers = a.num_heads, a.dim_per_head, len(fl.transformer.layers)
        ref = LMStep(fl, qkv_w)
        self.qkv_w = qkv_w
        self.register_buffer("audio_cond", ref.audio_cond.view(1, 1, -1).clone())
        self.register_buffer("tcond", ref.tcond.view(1, -1).clone())
        self.register_buffer("perm", torch.arange(self.hd).view(-1, 2).flip(1).reshape(-1))

    def forward(self, prefix, latent, noise, cos, sin, bias, *past):
        fl, H, D = self.fl, self.heads, self.hd
        x = torch.cat([prefix, fl.input_linear(latent[:, None, :]) + self.audio_cond], dim=1)  # [B, Tq, d]
        b, tq = x.shape[0], x.shape[1]
        present = []
        for i, layer in enumerate(fl.transformer.layers):
            at = layer.self_attn
            q, k, v = F.linear(layer.norm1(x), self.qkv_w[i]).chunk(3, dim=-1)
            q = q.reshape(b, tq, H, D).transpose(1, 2)
            k = k.reshape(b, tq, H, D).transpose(1, 2)
            v = v.reshape(b, tq, H, D).transpose(1, 2)
            q = q * cos + q[..., self.perm] * sin
            k = k * cos + k[..., self.perm] * sin
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            present += [k, v]
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) + bias, dim=-1)
            x = x + at.out_proj(torch.matmul(att, v).transpose(1, 2).reshape(b, tq, H * D))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x)), approximate=layer.gelu_approx))
        z = fl.out_norm(x[:, -1])
        eos = fl.out_eos(z)[:, 0]
        return (self.head(z, noise), eos, *present)

    head = LMStep.head


def fp16_storage(path: Path, min_bytes: int = 1024) -> None:
    """Store the fp32 initializers of `path` as fp16 + a Cast back to fp32 at load: half the file, the maths stays fp32.
    Measured on the encoder: half the file, same compute speed, latent relative L2 error 3.5e-4, BUT ORT folds the casts at load:
    load 1.06 s vs 0.59 s and peak RAM 1244 vs 818 MiB, so it is off by default. (int8 was 3x slower and 36% off.)"""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(path))
    keep, casts = [], []
    for t in m.graph.initializer:
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.nbytes >= min_bytes:
            keep.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_f16"))
            casts.append(
                helper.make_node("Cast", [t.name + "_f16"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name)
            )
        else:
            keep.append(t)
    nodes = list(m.graph.node)
    del m.graph.initializer[:], m.graph.node[:]
    m.graph.initializer.extend(keep)
    m.graph.node.extend(casts + nodes)
    onnx.save(m, str(path))


def externalize(models: list[Path], weights: Path, min_bytes: int = 1024) -> dict:
    """Move every initializer >= min_bytes of the given ONNX files into ONE external weights file, storing identical tensors once.
    onnxruntime maps that file instead of copying it (half the RAM at the same speed); graphs that share the file share the pages."""
    import hashlib

    import onnx
    from onnx import TensorProto, numpy_helper
    from onnx.external_data_helper import set_external_data

    index: dict[str, tuple[int, int]] = {}
    total = unique = 0
    with open(weights, "wb") as w:
        for path in models:
            m = onnx.load(str(path))
            for t in m.graph.initializer:
                raw = t.raw_data if t.HasField("raw_data") else numpy_helper.to_array(t).tobytes()
                if len(raw) < min_bytes:
                    continue
                key = hashlib.sha256(raw).hexdigest()
                if key not in index:
                    pad = (-w.tell()) % 64
                    w.write(b"\0" * pad)
                    index[key] = (w.tell(), len(raw))
                    w.write(raw)
                    unique += len(raw)
                total += len(raw)
                off, n = index[key]
                if not t.HasField("raw_data"):
                    t.raw_data = raw  # set_external_data wants raw_data to be present
                del t.external_data[:]
                set_external_data(t, weights.name, offset=off, length=n)
                for f in ("raw_data", "float_data", "int32_data", "int64_data", "double_data"):
                    t.ClearField(f)
                t.data_location = TensorProto.EXTERNAL
            onnx.save_model(m, str(path))
    return dict(total_mb=total / 2**20, stored_mb=unique / 2**20)


class Encoder(nn.Module):
    def __init__(self, codec):
        super().__init__()
        self.enc = codec.encoder

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.enc(wav).transpose(1, 2)


class Decoder(nn.Module):
    def __init__(self, codec, emb_mean: torch.Tensor, emb_std: torch.Tensor):
        super().__init__()
        self.dec = codec.decoder
        self.register_buffer("mean", emb_mean.detach().float())
        self.register_buffer("std", emb_std.detach().float())

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.dec((latents * self.std + self.mean).transpose(1, 2))


# ----------------------------------------------------------------------------- loading


def load_student(weights: Path, variant: str, checkpoint: Path | None):
    from donglaotts.inference import DongLaoTTS as Torch

    tts = Torch.from_pretrained(weights, variant=variant, device="cpu", checkpoint=checkpoint)
    return tts.flow_lm.eval(), tts.codec.eval(), tts.config


# ----------------------------------------------------------------------------- export + checks


def _export(module, example, path: Path, in_names, out_names, dynamic):
    with torch.no_grad():
        torch.onnx.export(
            module,
            example,
            str(path),
            input_names=in_names,
            output_names=out_names,
            dynamic_axes=dynamic,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    import onnx

    onnx.checker.check_model(str(path))


def _batch_example(lm_m, fl, cos_t, sin_t, pre_rows):
    """Inputs of the batch graph for rows with prefixes `pre_rows` ([1, Tp_i, d] each): left-padded, with per-row rope rows and masks."""
    n, d = len(pre_rows), fl.dim
    tps = [p.shape[1] for p in pre_rows]
    tp = max(tps)
    pad = [tp - t for t in tps]
    prefix = torch.zeros(n, tp, d)
    for i, p in enumerate(pre_rows):
        prefix[i, pad[i] :] = p[0]
    tq = tp + 1
    idx = torch.arange(tq)
    pos = torch.stack([(idx - pad[i]).clamp(min=0) for i in range(n)])  # [B, Tq]
    cos, sin = cos_t[pos][:, None], sin_t[pos][:, None]  # [B, 1, Tq, D]
    ok = torch.stack([(idx >= pad[i]) for i in range(n)])  # [B, Tk]
    allow = (idx[None, None, :] <= idx[None, :, None]) & ok[:, None, :]
    bias = torch.where(allow, 0.0, -1e9)[:, None]
    return prefix, cos, sin, bias, tps


def export_lm_batch(fl, bm, lm_m, out: Path, cos_t, sin_t, ldim: int, extra: dict) -> None:
    """lm_batch.onnx: prefill and steps for B rows in one graph (rows of different prompt length are left-padded and masked)."""
    nl, H, D, d = bm.n_layers, bm.heads, bm.hd, fl.dim
    pnames = [f"past_{kv}_{i}" for i in range(nl) for kv in "kv"]
    qnames = [f"present_{kv}_{i}" for i in range(nl) for kv in "kv"]
    rows = [torch.randn(1, 9, d), torch.randn(1, 6, d)]
    prefix, cos, sin, bias, _ = _batch_example(lm_m, fl, cos_t, sin_t, rows)
    ex = (
        prefix,
        torch.randn(2, ldim),
        torch.randn(2, ldim),
        *[v.repeat(2, 1) for v in extra.values()],
        cos,
        sin,
        bias,
        *[torch.zeros(2, H, 0, D) for _ in range(2 * nl)],
    )
    dyn = {
        "prefix": {0: "b", 1: "tp"},
        "latent": {0: "b"},
        "noise": {0: "b"},
        "cos": {0: "b", 2: "tq"},
        "sin": {0: "b", 2: "tq"},
        "bias": {0: "b", 2: "tq", 3: "tk"},
        "next_latent": {0: "b"},
        "eos_logit": {0: "b"},
        **{n: {0: "b", 2: "past"} for n in pnames},
        **{n: {0: "b", 2: "total"} for n in qnames},
        **{n: {0: "b"} for n in extra},
    }
    with torch.no_grad():
        _export(
            bm,
            ex,
            out / "lm_batch.onnx",
            ["prefix", "latent", "noise", *extra, "cos", "sin", "bias", *pnames],
            ["next_latent", "eos_logit", *qnames],
            dyn,
        )


def main(
    weights: Path = Path("weights/v1"),
    out: Path | None = None,
    variant: str = "student",
    checkpoint: Path | None = None,
    tol: float = 2e-3,
    external: bool = True,
    encoder_fp16: bool = False,
) -> None:
    """Export `variant` of a release directory to ONNX. Default out: <weights>/onnx/<variant>."""
    weights = Path(weights)
    out = Path(out) if out else weights / "onnx" / variant
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("*.onnx")) + list(
        out.glob("*.weights")
    ):  # a previous export: never mix files of two exports
        old.unlink()
    t0 = time.time()
    fl, codec, cfg_model = load_student(weights, variant, checkpoint)
    d, ldim = fl.dim, fl.ldim
    print(f"{variant} | {sum(p.numel() for p in fl.parameters()) / 1e6:.1f}M params | export -> {out}")

    qkv = scaled_qkv(fl)
    classes = (PrefixEmbed, LMStep, LMStepFast, LMStepBatch)
    speaker_dim = cfg_model.flow_lm.flow.speaker_dim
    if speaker_dim:  # DongLao-TTS v2: the same graphs plus an "spk" input, and speaker.onnx
        from donglaottsv2 import onnx_export as v2

        classes = (v2.PrefixEmbed, v2.LMStep, v2.LMStepFast, v2.LMStepBatch)
    prefix_m = classes[0](fl).eval()
    lm_m, fast_m, batch_m = (c(fl, qkv).eval() for c in classes[1:])
    enc_m, dec_m = (
        Encoder(codec).eval(),
        Decoder(codec, fl.emb_mean, fl.emb_std).eval(),
    )  # dec_m: the one-shot reference
    sdec_m = StreamingDecoder(codec, fl.emb_mean, fl.emb_std).eval()
    nl, H, D = lm_m.n_layers, lm_m.heads, lm_m.hd
    torch.manual_seed(0)

    tokens = torch.randint(1, 60, (1, 40))
    voice = torch.randn(1, 62, ldim) * 0.5
    extra: dict[str, torch.Tensor] = {}  # further inputs of the LM graphs
    if speaker_dim:
        voice = v2.example_voice(voice)
        extra = {"spk": v2.speaker_of(voice)}
    xv = tuple(extra.values())
    xf = {k: v.numpy() for k, v in extra.items()}
    wav = torch.randn(1, 1, 1920 * 20) * 0.05
    lat = torch.randn(1, 25, ldim)
    past0 = [torch.zeros(1, H, 0, D) for _ in range(2 * nl)]
    pnames = [f"past_{kv}_{i}" for i in range(nl) for kv in "kv"]
    qnames = [f"present_{kv}_{i}" for i in range(nl) for kv in "kv"]
    snames_in = [f"state_{i}" for i in range(len(sdec_m.state_shapes))]
    snames_out = [f"new_state_{i}" for i in range(len(sdec_m.state_shapes))]
    ang = torch.arange(4096, dtype=torch.float32)[:, None] * lm_m.rope_freqs[None]
    cos_t = ang.cos().repeat_interleave(2, dim=-1)  # [pos, D]
    sin_t = torch.stack([-ang.sin(), ang.sin()], dim=-1).reshape(4096, -1)  # out_r = xr c - xi s ; out_i = xr s + xi c

    with torch.no_grad():
        pre = prefix_m(tokens, voice)
        o0 = lm_m(pre, torch.randn(1, ldim), torch.randn(1, ldim), *xv, *past0)
        pos0 = pre.shape[1] + 1
        fdyn = {**{n: {2: "past"} for n in pnames}, **{n: {2: "total"} for n in qnames}}
        _export(
            prefix_m,
            (tokens, voice),
            out / "prefix.onnx",
            ["tokens", "voice"],
            ["prefix"],
            {"tokens": {1: "t"}, "voice": {1: "tv"}, "prefix": {1: "p"}},
        )
        _export(
            lm_m,
            (pre, torch.randn(1, ldim), torch.randn(1, ldim), *xv, *past0),
            out / "lm_step.onnx",
            ["prefix", "latent", "noise", *extra, *pnames],
            ["next_latent", "eos_logit", *qnames],
            {"prefix": {1: "tp"}, **fdyn},
        )
        _export(
            fast_m,
            (
                torch.randn(1, ldim),
                torch.randn(1, ldim),
                *xv,
                cos_t[pos0].view(1, 1, 1, -1),
                sin_t[pos0].view(1, 1, 1, -1),
                *o0[2:],
            ),
            out / "lm_step_fast.onnx",
            ["latent", "noise", *extra, "cos", "sin", *pnames],
            ["next_latent", "eos_logit", *qnames],
            fdyn,
        )
        export_lm_batch(fl, batch_m, lm_m, out, cos_t, sin_t, ldim, extra)
        _export(
            enc_m,
            (wav,),
            out / "encoder.onnx",
            ["wave"],
            ["voice_latents"],
            {"wave": {2: "n"}, "voice_latents": {1: "f"}},
        )
        _export(
            sdec_m,
            (lat[:, :4], *sdec_m.init_states()),
            out / "decoder_stream.onnx",
            ["latents", *snames_in],
            ["wave", *snames_out],
            {"latents": {1: "f"}, "wave": {2: "n"}},
        )
    if encoder_fp16:  # only worth it to ship a smaller file: see fp16_storage
        fp16_storage(out / "encoder.onnx")
    print(f"graphs written in {time.time() - t0:.0f}s")
    if external:
        lm_pack = externalize(
            [out / "prefix.onnx", out / "lm_step.onnx", out / "lm_step_fast.onnx", out / "lm_batch.onnx"],
            out / "lm.weights",
        )
        externalize([out / "encoder.onnx"], out / "encoder.weights")
        externalize([out / "decoder_stream.onnx"], out / "decoder.weights")
        print(
            f"external weights: lm graphs hold {lm_pack['total_mb']:.0f} MB of tensors, stored once = {lm_pack['stored_mb']:.0f} MB (shared file)"
        )

    # --- parity against PyTorch, on the FINAL files
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    names = ("prefix", "lm_step", "lm_step_fast", "lm_batch", "encoder", "decoder_stream")
    sess = {n: ort.InferenceSession(str(out / f"{n}.onnx"), so, providers=["CPUExecutionProvider"]) for n in names}
    errs = {}
    with torch.no_grad():
        r = sess["prefix"].run(None, {"tokens": tokens.numpy(), "voice": voice.numpy()})[0]
        errs["prefix"] = float(np.abs(r - pre.numpy()).max())
        e_ref = enc_m(wav)
        e_got = sess["encoder"].run(None, {"wave": wav.numpy()})[0]
        enc_rel = float(
            np.linalg.norm(e_got - e_ref.numpy()) / np.linalg.norm(e_ref.numpy())
        )  # relative L2 (fp16 weight storage)
        # streaming decoder: uneven chunks (incl. 1 frame) vs the one-shot decode of the same latents
        w_ref = dec_m(lat)[0, 0].numpy()
        st = {n: z.numpy() for n, z in zip(snames_in, sdec_m.init_states(), strict=True)}
        parts, i = [], 0
        for c in (1, 3, 8, 5, 1, 4, 3):
            o = sess["decoder_stream"].run(None, {"latents": lat[:, i : i + c].numpy(), **st})
            parts.append(o[0][0, 0])
            st = dict(zip(snames_in, o[1:], strict=True))
            i += c
        errs["decoder_stream"] = float(np.abs(np.concatenate(parts) - w_ref).max())
        # lm_step: a full prefill + 12 cached steps vs the torch module
        noises = [torch.randn(1, ldim) * 0.5**0.5 for _ in range(13)]
        feed_past = {n: np.zeros((1, H, 0, D), np.float32) for n in pnames}
        t_past = list(past0)
        x = fl.bos_emb.detach().view(1, -1)
        px = pre
        worst_lat = worst_eos = worst_kv = 0.0
        for s_ in range(13):
            ref = lm_m(px, x, noises[s_], *xv, *t_past)
            outs = sess["lm_step"].run(
                None, {"prefix": px.numpy(), "latent": x.numpy(), "noise": noises[s_].numpy(), **xf, **feed_past}
            )
            worst_lat = max(worst_lat, float(np.abs(outs[0] - ref[0].numpy()).max()))
            worst_eos = max(worst_eos, float(np.abs(outs[1] - ref[1].numpy()).max()))
            worst_kv = max(
                worst_kv, max(float(np.abs(o - r2.numpy()).max()) for o, r2 in zip(outs[2:], ref[2:], strict=True))
            )
            t_past = list(ref[2:])
            feed_past = dict(zip(pnames, outs[2:], strict=True))
            x = torch.from_numpy(outs[0])
            px = torch.zeros(1, 0, d)
        errs.update(lm_latent=worst_lat, lm_eos=worst_eos, lm_kv=worst_kv)
        # the torch module itself vs the library's generate loop (same noise): proves the rewrite, not only the export
        from donglaotts.models.sampling import generate

        orig_noise: list[torch.Tensor] = []
        torch.manual_seed(1)
        gen = generate(
            fl,
            [tokens[0]],
            [voice[0]],
            max_frames=12,
            temp=0.5,
            cfg_coef=1.0,
            eos_threshold=1e9,
            eos_countdown=1,
            noises=orig_noise,
        )[0]
        t_past = list(past0)
        x = fl.bos_emb.detach().view(1, -1)
        px = pre
        frames = []
        for s_ in range(12):
            o = lm_m(px, x, orig_noise[s_].view(1, -1).float(), *xv, *t_past)
            frames.append(o[0])
            x, t_past, px = o[0], list(o[2:]), torch.zeros(1, 0, d)
        errs["rewrite_vs_generate"] = float((torch.cat(frames, 0) * fl.emb_std + fl.emb_mean - gen).abs().max())
        # fast one-frame graph vs the general graph (12 cached steps from a real prefill)
        past_t = list(o0[2:])
        x = o0[0]
        w_lat = w_eos = 0.0
        for s_ in range(12):
            pos = pos0 + s_
            nz = torch.randn(1, ldim) * 0.5**0.5
            ref = lm_m(torch.zeros(1, 0, d), x, nz, *xv, *past_t)
            got = sess["lm_step_fast"].run(
                None,
                {
                    "latent": x.numpy(),
                    "noise": nz.numpy(),
                    **xf,
                    "cos": cos_t[pos].view(1, 1, 1, -1).numpy(),
                    "sin": sin_t[pos].view(1, 1, 1, -1).numpy(),
                    **dict(zip(pnames, [t.numpy() for t in past_t], strict=True)),
                },
            )
            w_lat = max(w_lat, float(np.abs(got[0] - ref[0].numpy()).max()))
            w_eos = max(w_eos, float(np.abs(got[1] - ref[1].numpy()).max()))
            past_t, x = list(ref[2:]), ref[0]
        errs.update(fast_latent=w_lat, fast_eos=w_eos)
        # batch graph: two rows with different prompt length (left-padded) vs the single-row module, prefill + 3 steps
        rows = [pre, torch.cat([pre[:, :3], pre[:, 9:]], dim=1)]
        bprefix, bcos, bsin, bbias, tps = _batch_example(lm_m, fl, cos_t, sin_t, rows)
        bn = torch.randn(2, ldim)
        x2 = fl.bos_emb.detach().view(1, -1).repeat(2, 1)
        feed = {n: np.zeros((2, H, 0, D), np.float32) for n in pnames}
        pads = [max(tps) - t for t in tps]
        ok = np.stack([np.arange(max(tps) + 1) >= p for p in pads])
        refs = [list(past0), list(past0)]
        worst_b = 0.0
        for s_ in range(4):
            if s_ == 0:
                inp = {"prefix": bprefix.numpy(), "cos": bcos.numpy(), "sin": bsin.numpy(), "bias": bbias.numpy()}
            else:
                ok = np.concatenate([ok, np.ones((2, 1), bool)], axis=1)
                posn = torch.tensor([t + s_ for t in tps])
                inp = {
                    "prefix": np.zeros((2, 0, d), np.float32),
                    "cos": cos_t[posn].view(2, 1, 1, -1).numpy(),
                    "sin": sin_t[posn].view(2, 1, 1, -1).numpy(),
                    "bias": np.where(ok, 0.0, -1e9).astype(np.float32)[:, None, None, :],
                }
            xf2 = {k: np.repeat(v, 2, axis=0) for k, v in xf.items()}
            got = sess["lm_batch"].run(None, {"latent": x2.numpy(), "noise": bn.numpy(), **xf2, **inp, **feed})
            for r_ in range(2):
                x_in = rows[r_] if s_ == 0 else torch.zeros(1, 0, d)
                ref = lm_m(x_in, x2[r_ : r_ + 1], bn[r_ : r_ + 1], *xv, *refs[r_])
                refs[r_] = list(ref[2:])
                worst_b = max(
                    worst_b,
                    float(np.abs(got[0][r_] - ref[0][0].numpy()).max()),
                    float(abs(got[1][r_] - ref[1][0].item())),
                )
            feed = dict(zip(pnames, got[2:], strict=True))
            x2 = torch.from_numpy(got[0])
        errs["batch_latent_eos"] = worst_b
    for k, v in errs.items():
        print(f"  parity {k:<22} max|err| = {v:.2e}")
    bad = {k: v for k, v in errs.items() if v > tol}
    assert not bad, f"parity failed (tol {tol}): {bad}"
    print(f"  parity encoder (relative L2)   = {enc_rel:.2e}")
    assert enc_rel < 2e-3, f"encoder parity failed: relative L2 {enc_rel}"
    errs["encoder_rel_l2"] = enc_rel
    del sess

    # --- side files
    from donglaotts.inference import pytorch_dir

    shutil.copy(pytorch_dir(weights) / "phonemes.json", out / "vocab.json")
    # Snake alphas: the standard graph folds them into constants, the GGUF converter needs them by name
    np.savez(
        out / "decoder_alpha.npz", **{k: v.numpy() for k, v in sdec_m.state_dict().items() if k.endswith(".alpha")}
    )
    v5: dict[str, np.ndarray] = {}  # v2 with prev_latent: what the GGUF converter needs by name (weights are [out, in])
    if getattr(fl, "separators", False):
        fusion = fl.flow_net.prev_fusion
        named = dict(spk_end=fl.spk_end_emb, voice_end=fl.voice_end_emb, text_end=fl.text_end_emb)
        named.update({f"prev_{n}": getattr(fusion, f"{n}_proj").weight for n in ("q", "kv", "out")})
        v5 = {k: v.detach().numpy().astype(np.float32) for k, v in named.items()}
    np.savez(
        out / "constants.npz",
        **v5,
        bos_emb=fl.bos_emb.detach().numpy().astype(np.float32),
        rope_cos=cos_t.numpy(),
        rope_sin=sin_t.numpy(),
    )
    cfg = dict(
        version=1,
        sample_rate=cfg_model.codec.sample_rate,
        frame_rate=cfg_model.codec.frame_rate,
        frame_size=codec.frame_size,
        latent_dim=ldim,
        d_model=d,
        n_layers=nl,
        n_heads=H,
        head_dim=D,
        max_voice_prompt_sec=5.0,
        decoder_states=[list(sh) for sh in sdec_m.state_shapes],
        decoder_graphs=dict(standard="decoder_stream.onnx"),
        batch_graphs=dict(lm="lm_batch.onnx"),
        defaults=dict(
            temp=cfg_model.default_temperature,
            eos_threshold=cfg_model.default_eos_threshold,
            eos_countdown=4,
            max_sec=20.0,
            fade_in_ms=20.0,
            fade_out_ms=40.0,
        ),
        source=dict(variant=variant, opset=OPSET),
        parity=errs,
    )
    if v5:
        cfg["prev_latent"] = True
    if speaker_dim:
        cfg.update(v2.export_speaker(weights, out, external, tol))
        cfg["defaults"]["seed"] = 0
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    print(f"DONE in {time.time() - t0:.0f}s -> {out}")
    for p in sorted(out.iterdir()):
        print(f"  {p.name:<20} {p.stat().st_size / 2**20:8.1f} MiB")
