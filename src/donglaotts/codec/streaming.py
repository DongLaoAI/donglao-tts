"""Stateful (streaming) form of the DongLao decoder: used by the ONNX export and by `DongLaoTTS.stream`."""

import torch
import torch.nn.functional as F
from torch import nn


class StreamingDecoder(nn.Module):
    """The donglaodec decoder with explicit state: processes T new latent frames and returns T*1920 samples + the new states, so a
    stream is decoded chunk by chunk with NO re-computation and the result equals the one-shot decode.
    Every causal conv keeps its last (k-1)*dilation input samples; every causal transposed conv keeps the (k-stride) overlapping tail of its
    output (overlap-add; its bias is added once, when a sample is emitted). The stateless parts (Snake, 1x1 convs, tanh) need nothing."""

    def __init__(self, codec, emb_mean: torch.Tensor, emb_std: torch.Tensor):
        super().__init__()
        import copy

        from donglaotts.codec.vae import CausalConv1d, CausalTransposeConv1d

        self.dec = copy.deepcopy(
            codec.decoder
        )  # its forwards are replaced below: keep the original decoder intact for the one-shot reference
        self.register_buffer("mean", emb_mean.detach().float())
        self.register_buffer("std", emb_std.detach().float())
        self._conv, self._convt = CausalConv1d, CausalTransposeConv1d
        self.state_shapes: list[tuple[int, int]] = []
        self._ctx: dict | None = None
        for m in self.dec.modules():
            if isinstance(m, CausalConv1d) and m._p > 0:
                self.state_shapes.append((m.in_channels, 2 * m._p))
                m.forward = self._conv_forward(m)
            elif isinstance(m, CausalTransposeConv1d):
                assert m.padding == (0,) and m.groups == 1 and m.dilation == (1,)
                k, st = m.kernel_size[0], m.stride[0]
                assert m._trim == k - st, (m._trim, k, st)  # the end trim equals the overlap: nothing is cut mid-stream
                self.state_shapes.append((m.out_channels, k - st))
                m.forward = self._convt_forward(m)
        # forward order == state order: the module traversal order above is the execution order of nn.Sequential blocks
        self.order_check: list[tuple[int, int]] = []

    def _conv_forward(self, m):
        def fwd(x):
            ctx = self._ctx
            xf = torch.cat([ctx["in"][ctx["i"]], x], dim=-1)
            ctx["out"].append(xf[..., -2 * m._p :])
            ctx["i"] += 1
            return torch.nn.Conv1d.forward(m, xf)

        return fwd

    def _convt_forward(self, m):
        """Transposed conv as a polyphase Conv1d. With kernel k = 2*stride, output sample u*s + r (r < s) of the overlap-add result is
        x[u] W0[:, :, r] + x[u-1] W1[:, :, r] (W0/W1 = first/second half of the kernel): a kernel-2 Conv1d over the zero-padded input that
        produces cout*s channels, then a reshape that interleaves the phases. Same arithmetic as ConvTranspose1d (differences ~1e-7), but
        onnxruntime's Conv is much faster than its ConvTranspose (measured: decoder 2.07 -> 1.42 ms/frame)."""
        k, st = m.kernel_size[0], m.stride[0]
        assert k == 2 * st
        w = m.weight.detach()  # [Cin, Cout, 2s]
        cin, cout = w.shape[0], w.shape[1]
        w0, w1 = w[:, :, :st], w[:, :, st:]
        # taps over the padded input xp[i] = x[i-1]:  out[u] = xp[u] W1 + xp[u+1] W0
        wc = torch.stack([w1, w0], dim=-1).permute(1, 2, 0, 3).reshape(cout * st, cin, 2).contiguous()
        name = f"poly_w{len(self.state_shapes)}"
        self.register_buffer(name, wc)

        def fwd(x):
            ctx = self._ctx
            T = x.shape[-1]
            y = F.conv1d(F.pad(x, (1, 1)), getattr(self, name))  # [B, cout*s, T+1], bias-free: overlap-add stays exact
            y = y.reshape(x.shape[0], cout, st, T + 1).permute(0, 1, 3, 2).reshape(x.shape[0], cout, (T + 1) * st)
            y = torch.cat([y[..., : k - st] + ctx["in"][ctx["i"]], y[..., k - st :]], dim=-1)
            ctx["out"].append(y[..., -(k - st) :])
            ctx["i"] += 1
            return y[..., : -(k - st)] + m.bias[None, :, None]

        return fwd

    def init_states(self) -> list[torch.Tensor]:
        return [torch.zeros(1, c, n) for c, n in self.state_shapes]

    def forward(self, latents: torch.Tensor, *states: torch.Tensor):
        self._ctx = dict(i=0, **{"in": list(states), "out": []})
        wav = self.dec((latents * self.std + self.mean).transpose(1, 2))
        outs = self._ctx["out"]
        assert self._ctx["i"] == len(states) == len(outs)
        return (wav, *outs)
