"""TurboCTC v2 graph (`--graph v2`): the Parakeet / Cohere 2 encoder recipe.

Same function contract as models.TurboCTCForCoreAI —

  ctc_<F> : (audio [1, F*320] f32, length [1] i32) -> ids [1, F//4] i32

— and the same in-graph fp32 front-end, but the conformer is rebuilt for the
GPU:

  - fp16 activations (the front-end and the mid-layer CTC softmax stay fp32);
  - q/k/v fused into one Linear; block attention as ONE composite SDPA call over
    [blocks, H, 128, D] with Shaw's relative-position term (q . rel) plus the
    key padding mask passed as the additive float mask (MLX computes the same
    bias with an einsum and adds it to the logits);
  - BatchNorm folded into the depthwise conv; the 0.5 feed-forward residual
    factor folded into each FFN's second Linear;
  - int8 weights with one scale per 32 input channels on every Linear
    (`quantize_int8_b32`); the depthwise convs and the rel-pos table stay fp16.

The encoder modules are shared by every window's wrapper, so one copy of the
(int8) weights serves all windows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .models import HOP, SUBSAMPLE, TurboCTCFrontEnd

DT = torch.float16
NEG = -30000.0  # additive mask value: exp() underflows to 0 in fp16 and fp32 alike


def _cat_linear(linears: list[nn.Linear]) -> nn.Linear:
    w = torch.cat([l.weight.detach() for l in linears], 0)
    out = nn.Linear(w.shape[1], w.shape[0], bias=any(l.bias is not None for l in linears))
    out.weight.data.copy_(w)
    if out.bias is not None:
        out.bias.data.copy_(torch.cat([
            l.bias.detach() if l.bias is not None else torch.zeros(l.weight.shape[0]) for l in linears]))
    return out


def _scaled_linear(lin: nn.Linear, s: float) -> nn.Linear:
    out = nn.Linear(lin.in_features, lin.out_features, bias=lin.bias is not None)
    out.weight.data.copy_(lin.weight.detach() * s)
    if lin.bias is not None:
        out.bias.data.copy_(lin.bias.detach() * s)
    return out


class _FF(nn.Module):
    """ln -> linear1 -> silu -> linear2 (x `scale`, folded)."""

    def __init__(self, ln: nn.LayerNorm, ff: nn.Module, scale: float):
        super().__init__()
        self.ln = ln
        self.linear1 = ff.linear1
        self.linear2 = _scaled_linear(ff.linear2, scale)

    def forward(self, h):
        return self.linear2(F.silu(self.linear1(self.ln(h))))


class _Attn(nn.Module):
    def __init__(self, ln: nn.LayerNorm, attn: nn.Module, attention_dists: torch.Tensor):
        super().__init__()
        self.ln = ln
        self.H, self.D, self.C = attn.config.num_attention_heads, attn.head_dim, attn.context_size
        self.scale = attn.scaling
        self.qkv = _cat_linear([attn.q_proj, attn.k_proj, attn.v_proj])
        self.o = attn.o_proj
        # rel[c, r, :] = rel_pos_emb[dists[c, r]] * scale, as [C, D, C] for the bias matmul
        rel = attn.rel_pos_emb.weight.detach()[attention_dists] * self.scale
        self.register_buffer("rel_t", rel.transpose(1, 2).contiguous())

    def forward(self, h, key_add):
        """h [1, T, d]; key_add [nb, 1, 1, C] additive key mask (0 / NEG) over T rounded up to whole blocks."""
        T = h.shape[1]
        H, D, C = self.H, self.D, self.C
        nb = -(-T // C)
        x = self.qkv(self.ln(h))
        if nb * C != T:                                                              # right-pad to whole blocks
            x = F.pad(x, (0, 0, 0, nb * C - T))
        x = x.view(nb, C, 3 * H, D).transpose(1, 2)                                 # [nb, 3H, C, D]
        q, k, v = x[:, :H], x[:, H:2 * H], x[:, 2 * H:]
        # Shaw bias[b, h, c, r] = q[b, h, c] . rel[c, r]
        bias = torch.matmul(q.permute(2, 0, 1, 3).reshape(C, nb * H, D), self.rel_t.to(q.dtype))   # [C, nb*H, C]
        bias = bias.view(C, nb, H, C).permute(1, 2, 0, 3) + key_add
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.scale)   # [nb, H, C, D]
        o = o.transpose(1, 2).reshape(1, nb * C, H * D)
        return self.o(o[:, :T] if nb * C != T else o)


class _Conv(nn.Module):
    def __init__(self, ln: nn.LayerNorm, conv: nn.Module):
        super().__init__()
        self.ln = ln
        self.lin1 = conv.pointwise_lin1
        self.lin2 = conv.pointwise_lin2
        dw, bn = conv.depthwise_conv, conv.norm
        s = (bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps))
        w = dw.weight.detach().double() * s.view(-1, 1, 1)
        b = bn.bias.detach().double() - bn.running_mean.detach().double() * s
        self.dw = nn.Conv1d(dw.in_channels, dw.out_channels, dw.kernel_size[0], stride=dw.stride[0],
                            padding=dw.padding[0], groups=dw.groups, bias=True)
        self.dw.weight.data.copy_(w.float())
        self.dw.bias.data.copy_(b.float())

    def forward(self, h, frame_mul):
        x = self.lin1(self.ln(h))
        a, g = x.chunk(2, dim=-1)
        x = a * torch.sigmoid(g) * frame_mul
        x = F.silu(self.dw(x.transpose(1, 2)))
        return self.lin2(x.transpose(1, 2))


class _Block(nn.Module):
    def __init__(self, layer: nn.Module, attention_dists: torch.Tensor, subsample: bool):
        super().__init__()
        self.subsample = subsample
        self.ff1 = _FF(layer.norm_feed_forward1, layer.feed_forward1, 0.5)
        self.attn = _Attn(layer.norm_self_att, layer.self_attn, attention_dists)
        self.conv = _Conv(layer.norm_conv, layer.conv)
        self.ff2 = _FF(layer.norm_feed_forward2, layer.feed_forward2, 0.5)
        self.norm_out = layer.norm_out

    def forward(self, h, frame_mul, key_add):
        h = h + self.ff1(h)
        h = h + self.attn(h, key_add)
        c = self.conv(h, frame_mul)
        if self.subsample:
            b, t, d = h.shape
            h = h.reshape(b, t // 2, 2, d).mean(dim=2) + c[:, : t // 2]
        else:
            h = h + c
        h = h + self.ff2(h)
        return self.norm_out(h)


class FastTurboCTCEncoder(nn.Module):
    """Window-independent encoder + CTC head: (feats [1, F, 320] f32, n_feat [1] i32) -> ids [1, F/4]."""

    def __init__(self, model: nn.Module):
        super().__init__()
        enc = model.encoder
        cfg = enc.config
        self.C = cfg.context_size
        self.subsample_layers = set(cfg.subsample_layers)
        self.mid = cfg.num_hidden_layers // 2
        dists = enc.compute_attention_dists()
        self.input_linear = enc.input_linear
        self.layers = nn.ModuleList([_Block(l, dists, i in self.subsample_layers) for i, l in enumerate(enc.layers)])
        self.out = enc.out
        self.out_mid = enc.out_mid   # the final CTC head is tied to `out` (ctc_head.weight is encoder.out.weight)
        self.dt = DT   # activation dtype (fp32 for an eager equivalence check)

    def _masks(self, t: int, n):
        """(frame_mul [1, t, 1], key_add [nb, 1, 1, C]) for a length-t stage with n valid frames."""
        C = self.C
        nb = -(-t // C)
        ok = (torch.arange(nb * C, dtype=torch.int32).view(1, nb * C) < n).to(self.dt)
        return ok[:, :t].view(1, t, 1), ((1 - ok) * NEG).view(nb, 1, 1, C)

    def forward(self, feats, n_feat):
        T = feats.shape[1]
        n = n_feat.view(1, 1)
        frame_mul, key_add = self._masks(T, n)
        h = self.input_linear(feats.to(self.dt)) * frame_mul
        for i, layer in enumerate(self.layers):
            h = layer(h, frame_mul, key_add)
            if i in self.subsample_layers:      # masks change only after a subsampling block
                n = torch.div(n, 2, rounding_mode="floor")
                frame_mul, key_add = self._masks(h.shape[1], n)
            if i + 1 == self.mid:
                p = torch.softmax(self.out(h).float(), dim=-1).to(self.dt)
                h = h + self.out_mid(p)
        return self.out(h).argmax(dim=-1).to(torch.int32)


class FastTurboCTCForCoreAI(nn.Module):
    """(audio [1, F*320], length [1] i32) -> ids [1, F//4] i32, sharing `encoder`."""

    def __init__(self, encoder: FastTurboCTCEncoder, frames: int):
        super().__init__()
        assert frames % SUBSAMPLE == 0, f"window {frames} must be a multiple of {SUBSAMPLE}"
        self.frames = frames
        self.mel = TurboCTCFrontEnd(frames)
        self.encoder = encoder
        self.register_buffer("out_pos", torch.arange(frames // SUBSAMPLE, dtype=torch.int32).unsqueeze(0))

    def forward(self, audio, length):
        feats = self.mel(audio)
        mel_frames = torch.div(length, HOP, rounding_mode="floor")
        n_feat = torch.div(mel_frames + 1, 2, rounding_mode="floor")
        ids = self.encoder(feats, n_feat)
        n_out = torch.div(n_feat, SUBSAMPLE, rounding_mode="floor")
        return torch.where(self.out_pos < n_out.view(1, 1), ids, torch.zeros_like(ids))
