#!/usr/bin/env python3
"""ONNX export (weights/v1/onnx/student) -> one GGUF file for the C++ runtime.  Needs: onnx, numpy, gguf (no torch).

    python3 tools/convert_gguf.py --models ../weights/v1/onnx/student --out donglaotts-f16.gguf --lm-type f16 --dec-type f16

What goes in (all weights come from the verified ONNX export, so the checkpoint/EMA/q-scale folding are exactly those of the ORT runtime):
  * LM backbone (6 x pre-LN transformer, qkv with 1/sqrt(d) folded into q), phoneme embedding, voice projection, input projection
  * flow head (6 AdaLN res blocks, 1-step LSD: the time condition is a constant, stored as head.tcond) and the EOS head
  * the streaming decoder (decoder_stream.onnx weights; the ConvTranspose layers are already stored as polyphase Conv1d weights)
  * vocab, defaults, shapes as GGUF metadata

Precision policy (--lm-type / --head-type / --dec-type / --small-type), per tensor group:
    lm     attention qkv/out + FFN up/down of the 6 backbone layers   (the bulk of the bytes read per frame)
    head   cond_embed + the AdaLN res-block matrices of the flow head
    small  embeddings, in/voice projections, final layer, EOS row, norms, biases, constants: f32 by default (they are tiny)
    dec    decoder 1x1 / polyphase conv weights (depthwise convs, Snake alpha, biases always stay f32)
Weights of type q8_0 are quantised per block of 32 input features (round to nearest), exactly as ggml does at run time.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

import gguf
from gguf import GGMLQuantizationType as Q

TYPES = {"f32": Q.F32, "f16": Q.F16, "q8_0": Q.Q8_0}
ALIGN = 64


def init_map(path: Path) -> dict[str, np.ndarray]:
    m = onnx.load(str(path), load_external_data=True)
    return {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}


class Out:
    def __init__(self, path: Path, types: dict[str, str], overrides: list[tuple[str, str]] = ()):
        self.overrides = [(re.compile(r), t) for r, t in overrides]
        self.w = gguf.GGUFWriter(str(path), "donglaotts")
        self.w.add_custom_alignment(ALIGN)
        self.types = types
        self.report: list[tuple[str, str, tuple, int]] = []

    def add(self, name: str, arr: np.ndarray, group: str = "small") -> None:
        arr = np.ascontiguousarray(arr.astype(np.float32))
        t = TYPES[self.types[group]]
        for rx, ty in self.overrides:  # --override REGEX=TYPE, first match wins
            if rx.search(name):
                t = TYPES[ty]
                break
        if arr.ndim < 2 or arr.shape[-1] % (32 if t == Q.Q8_0 else 1):  # vectors / odd rows stay f32
            t = Q.F32
        if t == Q.F32:
            data = arr
        elif t == Q.F16:
            data = arr.astype(np.float16)
        else:
            data = gguf.quants.quantize(arr, t)
        self.w.add_tensor(name, data, raw_dtype=t)
        self.report.append((name, t.name, tuple(arr.shape), data.nbytes))


def convert(models: Path, out_path: Path, types: dict[str, str], overrides: list[tuple[str, str]] = ()) -> None:
    cfg = json.loads((models / "config.json").read_text())
    vocab = json.loads((models / "vocab.json").read_text())
    consts = np.load(models / "constants.npz")
    lm = init_map(models / "lm_step_fast.onnx")
    pre = init_map(models / "prefix.onnx")
    dec = {
        k: v
        for k, v in init_map(models / "decoder_stream.onnx").items()
        if not k.startswith("onnx::Mul_") and not k.startswith("onnx::Reciprocal_")
    }
    dec.update(np.load(models / "decoder_alpha.npz"))  # Snake alphas (folded into constants inside the ONNX graph)
    o = Out(out_path, types, overrides)
    d, L = cfg["d_model"], cfg["n_layers"]
    spk_dim = cfg.get("speaker_dim", 0)  # DongLao-TTS v2

    # ---- prefix: [bos_before_voice | voice @ W | embed(tokens)]
    o.add("tok_embd.weight", pre["fl.conditioner.embed.weight"])  # [V, d] -> ggml ne = [d, V]
    matmuls = {pre[k].shape[0]: pre[k] for k in pre if k.startswith("onnx::MatMul_")}  # by input width
    o.add("voice_proj.weight", matmuls[cfg["latent_dim"]].T)  # ONNX MatMul weight is [in, out]; ggml wants [out, in]
    if spk_dim:
        o.add("speaker_proj.weight", matmuls[spk_dim].T)
    o.add("bos_before_voice", pre["fl.bos_before_voice"].reshape(d))
    o.add("bos_latent", consts["bos_emb"])
    # ---- backbone
    mm = sorted((k for k in lm if k.startswith("onnx::MatMul_")), key=lambda k: int(k.split("_")[1]))
    spk_layers = [lm[k] for k in mm if spk_dim and lm[k].shape[0] == spk_dim]  # head blocks in order, then the final layer
    mm = [k for k in mm if not (spk_dim and lm[k].shape[0] == spk_dim)]
    prev = cfg.get("prev_latent", False)  # v2 with separator tokens and the previous-frame fusion of the head
    if prev:  # the fusion projections have the shape of backbone matrices: told apart by value
        fusion = [consts[f"prev_{n}"].T for n in ("q", "kv", "out")]
        mm = [k for k in mm if not any(lm[k].shape == f.shape and np.array_equal(lm[k], f) for f in fusion)]
    assert len(mm) == 1 + 4 * L, len(mm)
    o.add("in_proj.weight", lm[mm[0]].T)
    o.add("audio_cond", lm["audio_cond"].reshape(d))
    ffn = lm[mm[3]].shape[1]
    for i in range(L):
        qkv, out, up, down = (lm[mm[1 + 4 * i + j]] for j in range(4))
        assert qkv.shape == (d, 3 * d) and out.shape == (d, d) and up.shape == (d, ffn) and down.shape == (ffn, d), (
            i,
            qkv.shape,
            out.shape,
            up.shape,
            down.shape,
        )
        p = f"blk.{i}."
        for nm, key in (("attn_norm", "norm1"), ("ffn_norm", "norm2")):
            o.add(p + nm + ".weight", lm[f"fl.transformer.layers.{i}.{key}.weight"])
            o.add(p + nm + ".bias", lm[f"fl.transformer.layers.{i}.{key}.bias"])
        o.add(p + "attn_qkv.weight", qkv.T, "lm")
        o.add(p + "attn_out.weight", out.T, "lm")
        o.add(p + "ffn_up.weight", up.T, "lm")
        o.add(p + "ffn_down.weight", down.T, "lm")
    o.add("out_norm.weight", lm["fl.out_norm.weight"])
    o.add("out_norm.bias", lm["fl.out_norm.bias"])
    o.add("eos.weight", lm["fl.out_eos.weight"].reshape(d))
    o.add("eos.bias", lm["fl.out_eos.bias"].reshape(1))
    # ---- flow head (1 step: the time condition is the constant tcond)
    h = "fl.flow_net."
    o.add("head.tcond", lm["tcond"].reshape(d))
    o.add("head.cond_embed.weight", lm[h + "cond_embed.weight"], "head")
    o.add("head.cond_embed.bias", lm[h + "cond_embed.bias"])
    o.add("head.in_proj.weight", lm[h + "input_proj.weight"])
    o.add("head.in_proj.bias", lm[h + "input_proj.bias"])
    nb = len({k.split(".")[3] for k in lm if k.startswith(h + "res_blocks.")})
    for i in range(nb):
        r, p = f"{h}res_blocks.{i}.", f"head.blk.{i}."
        o.add(p + "ln.weight", lm[r + "in_ln.weight"])
        o.add(p + "ln.bias", lm[r + "in_ln.bias"])
        o.add(p + "mlp0.weight", lm[r + "mlp.0.weight"], "head")
        o.add(p + "mlp0.bias", lm[r + "mlp.0.bias"])
        o.add(p + "mlp1.weight", lm[r + "mlp.2.weight"], "head")
        o.add(p + "mlp1.bias", lm[r + "mlp.2.bias"])
        o.add(p + "ada.weight", lm[r + "adaLN_modulation.1.weight"], "head")
        o.add(p + "ada.bias", lm[r + "adaLN_modulation.1.bias"])
    if spk_dim:
        assert [m.shape[1] for m in spk_layers] == [3 * d] * nb + [2 * d], [m.shape for m in spk_layers]
        for i, m in enumerate(spk_layers[:-1]):
            o.add(f"head.blk.{i}.spk.weight", m.T, "head")
        o.add("head.final.spk.weight", spk_layers[-1].T, "head")
    if prev:
        for name in ("spk_end", "voice_end", "text_end"):
            o.add(f"sep.{name}", consts[name])
        f = h + "prev_fusion."
        o.add("head.prev.cond.weight", lm[f + "cond_proj.weight"], "head")
        o.add("head.prev.cond.bias", lm[f + "cond_proj.bias"])
        o.add("head.prev.ln.weight", lm[f + "norm.weight"])
        o.add("head.prev.ln.bias", lm[f + "norm.bias"])
        for name in ("q", "kv", "out"):
            o.add(f"head.prev.{name}.weight", consts[f"prev_{name}"], "head")
        o.w.add_uint32("donglaotts.prev_latent", 1)
    o.add("head.final.ada.weight", lm[h + "final_layer.adaLN_modulation.1.weight"], "head")
    o.add("head.final.ada.bias", lm[h + "final_layer.adaLN_modulation.1.bias"])
    o.add("head.final.linear.weight", lm[h + "final_layer.linear.weight"])
    o.add("head.final.linear.bias", lm[h + "final_layer.linear.bias"])
    o.add("rope_cos", consts["rope_cos"])  # [4096, 64], kept for parity checks of the on-the-fly rope
    o.add("rope_sin", consts["rope_sin"])
    # ---- decoder (2-D matrices for the GEMM-shaped convs; depthwise convs [C, 7], Snake alpha [C], biases stay f32)
    o.add("dec.mean", dec["mean"])
    o.add("dec.std", dec["std"])
    for k, v in dec.items():
        if k in ("mean", "std") or k.startswith("onnx::Add_") or k.startswith("poly_w"):
            continue
        name = "dec." + k.removeprefix("dec.")
        if k.endswith(".alpha"):
            o.add(name, v.reshape(-1))
        elif (
            k.endswith(".weight") and v.ndim == 3 and v.shape[1] == 1 and v.shape[2] == 7 and v.shape[0] > 1
        ):  # depthwise k=7 (and the 48->1 head below)
            o.add(name, v.reshape(v.shape[0], 7))
        elif k.endswith(".weight") and v.ndim == 3 and v.shape[2] == 1:  # pointwise conv -> matrix [cout, cin]
            o.add(name, v.reshape(v.shape[0], v.shape[1]), "dec")
        elif k == "dec.model.7.weight":  # last conv 48 -> 1, k = 7: stored [1, 48, 7]
            o.add(name, v.reshape(1, 48, 7).transpose(0, 2, 1).reshape(7, 48))  # [tap, cin]
        else:
            o.add(name, v)  # biases
    polys = sorted((k for k in dec if k.startswith("poly_w")), key=lambda k: int(k[6:]))
    biases = {
        int(v.shape[1]): v.reshape(-1) for k, v in dec.items() if k.startswith("onnx::Add_")
    }  # ConvTranspose bias [1, C, 1] by channel count
    for i, k in enumerate(
        polys
    ):  # [cout*stride, cin, 2]: rows [0, M) = tap on x[t-1] (kept as state), rows [M, 2M) = tap on x[t]
        w = dec[k]
        o.add(f"dec.up{i}.weight", np.concatenate([w[:, :, 0], w[:, :, 1]], axis=0), "dec")
        cout = dec[f"dec.model.{2 + i}.block.2.block.0.alpha"].shape[1]
        o.add(f"dec.up{i}.bias", biases[cout])
    # ---- metadata
    w = o.w
    df = cfg["defaults"]
    for key, val in (
        ("sample_rate", cfg["sample_rate"]),
        ("frame_size", cfg["frame_size"]),
        ("latent_dim", cfg["latent_dim"]),
        ("d_model", d),
        ("n_layers", L),
        ("n_heads", cfg["n_heads"]),
        ("head_dim", cfg["head_dim"]),
        ("ffn_dim", int(ffn)),
        ("head_blocks", nb),
        ("max_voice_prompt_frames", int(cfg["max_voice_prompt_sec"] * cfg["frame_rate"])),
        ("eos_countdown", df["eos_countdown"]),
    ):
        w.add_uint32(f"donglaotts.{key}", int(val))
    if spk_dim:
        w.add_uint32("donglaotts.speaker_dim", int(spk_dim))
    for key, val in (
        ("frame_rate", cfg["frame_rate"]),
        ("temp", df["temp"]),
        ("eos_threshold", df["eos_threshold"]),
        ("max_sec", df["max_sec"]),
        ("fade_in_ms", df["fade_in_ms"]),
        ("fade_out_ms", df["fade_out_ms"]),
        ("rope_max_period", 10000.0),
    ):
        w.add_float32(f"donglaotts.{key}", float(val))
    w.add_array("donglaotts.vocab", list(vocab["symbols"]))
    w.add_array(
        "donglaotts.decoder_states", [int(x) for s in cfg["decoder_states"] for x in s]
    )  # (channels, length) pairs
    w.add_string("donglaotts.source", json.dumps(cfg.get("source", {})))
    w.add_string("donglaotts.precision", json.dumps(dict(types, overrides=[list(x) for x in overrides])))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tot = sum(r[3] for r in o.report)
    by: dict[str, int] = {}
    for n, t, s, b in o.report:
        by[t] = by.get(t, 0) + b
    print(
        f"wrote {out_path}  {tot / 2**20:.1f} MiB, {len(o.report)} tensors; bytes by type: "
        + ", ".join(f"{k} {v / 2**20:.1f} MiB" for k, v in sorted(by.items()))
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models", default=str(Path(__file__).resolve().parents[2] / "weights" / "v1" / "onnx" / "student")
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm-type", default="f32", choices=TYPES)
    ap.add_argument("--head-type", default=None, choices=TYPES, help="default: same as --lm-type")
    ap.add_argument("--dec-type", default="f32", choices=TYPES)
    ap.add_argument("--small-type", default="f32", choices=TYPES)
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="REGEX=TYPE",
        help="e.g. 'attn_qkv=f16' (tensor-name regex; first match wins)",
    )
    a = ap.parse_args()
    ov = [tuple(x.rsplit("=", 1)) for x in a.override]
    convert(
        Path(a.models),
        Path(a.out),
        dict(lm=a.lm_type, head=a.head_type or a.lm_type, dec=a.dec_type, small=a.small_type),
        ov,
    )
