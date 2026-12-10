"""Qwen3-ASR v4 decode loop (`--graph v4`): the v3 two-level loop with fewer kernels per step.

Same contract as fast3.FastQ3Loop2ForCoreAI:
  decode_q3(first [1] i32, plen [1] i32, kv [2, L, KV, BMAX, D] f16) -> seq [N] i32, n [1] i32

`opts` (a set of strings) selects the structural changes; `Q3_EXP` (env, comma list) selects
microbenchmark ablations that break the output on purpose (never in a shipped asset).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

from .fast import DT, REPEAT_WINDOW, FastQ3LM, _rms, _rope
from .fast3 import KERNELS, _is_eos, _ix, metal_gqa3

_EXP = set(filter(None, os.environ.get("Q3_EXP", "").split(",")))


# ---------------------------------------------------------------- attention with q/k norm + RoPE fused
# input: the raw qkv GEMV row [1, (H + 2 KV) * D]; output [1, (H + 2 KV) * D]: o for the H query heads,
# then the step's own (normed, rotated) k rows and v rows (written by the first query head of a group).

def _gqa3f_src():
    pro = f"""
    const int h = int(tg.x);
    const int kh = h / GQ;
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    threadgroup float qs[128];
    threadgroup float ks[128];
    threadgroup float vs[128];
    threadgroup float nrm[8];
    float val = 0.0f;
    if (t < 128) val = float(qkv[{_ix('0', 'h * 128 + t')}]);
    else if (t < 256) val = float(qkv[{_ix('0', '(HQ + kh) * 128 + t - 128')}]);
    else if (t < 384) vs[t - 256] = float(qkv[{_ix('0', '(HQ + KVH + kh) * 128 + t - 256')}]);
    const float sq = simd_sum(val * val);
    if (lane == 0 && sg < 8) nrm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 256) {{
        const int d = t & 127;
        const int b = (t >> 7) * 4;
        const float r = rsqrt((nrm[b] + nrm[b + 1] + nrm[b + 2] + nrm[b + 3]) / 128.0f + EPS);
        const float wgt = t < 128 ? float(wq[{_ix('d')}]) : float(wk[{_ix('d')}]);
        const float y = float(half(val * r * wgt));
        if (t < 128) qs[d] = y; else ks[d] = y;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rot = 0.0f;
    if (t < 256) {{
        const int d = t & 127;
        threadgroup float* src = t < 128 ? qs : ks;
        const float other = d < 64 ? -src[d + 64] : src[d - 64];
        rot = float(half(src[d] * float(cosv[{_ix('d')}]) + other * float(sinv[{_ix('d')}])));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) qs[t] = rot; else if (t < 256) ks[t - 128] = rot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h % GQ == 0 && t < 128) {{
        o[{_ix('0', '(HQ + kh) * 128 + t')}] = half(ks[t]);
        o[{_ix('0', '(HQ + KVH + kh) * 128 + t')}] = half(vs[t]);
    }}
    const int np = min(int(plen[{_ix('0')}]), BMAX);
    const int ng = min(int(ngen[{_ix('0')}]), NGEN);
    const int nb = min(int(nblk[{_ix('0')}]), NBLK);
    const int e1 = np + ng, e2 = np + ng + nb;
    const int tot = e2 + 1;
    threadgroup float p[BMAX + NGEN + NBLK + 1];
    threadgroup float red[32];
    threadgroup float4 part4[32 * 32];
    const float q0 = qs[lane], q1 = qs[lane + 32], q2 = qs[lane + 64], q3 = qs[lane + 96];
"""

    def k4(t, l, r):
        return " + ".join(f"q{j} * float({t}[{_ix(l, 'LI', 'kh', r, f'lane + {32 * j}')}])" for j in range(4))

    def v4(t, l, r):
        return ", ".join(f"float({t}[{_ix(l, 'LI', 'kh', r, f'lane * 4 + {j}')}])" for j in range(4))

    body = f"""
    float mloc = -INFINITY;
    for (int m = sg; m < tot; m += 32) {{
        float a;
        if (m < np) a = {k4('kp', '0', 'm')};
        else if (m < e1) a = {k4('kg', '0', 'm - np')};
        else if (m < e2) a = {k4('kb', '0', 'm - e1')};
        else a = q0 * ks[lane] + q1 * ks[lane + 32] + q2 * ks[lane + 64] + q3 * ks[lane + 96];
        a = simd_sum(a) * SCALE;
        if (lane == 0) p[m] = a;
        mloc = max(mloc, a);
    }}
"""
    body += f"""
    if (lane == 0) red[sg] = mloc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = red[0];
    for (int j = 1; j < 32; ++j) mx = max(mx, red[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sl = 0.0f;
    for (int m = t; m < tot; m += 1024) {{ float e = exp(p[m] - mx); p[m] = e; sl += e; }}
    sl = simd_sum(sl);
    if (lane == 0) red[sg] = sl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = 0.0f;
    for (int j = 0; j < 32; ++j) sm += red[j];
    float4 a4 = float4(0.0f);
    for (int m = sg; m < tot; m += 32) {{
        float4 v;
        if (m < np) v = float4({v4('vp', '1', 'm')});
        else if (m < e1) v = float4({v4('vg', '1', 'm - np')});
        else if (m < e2) v = float4({v4('vb', '1', 'm - e1')});
        else v = float4(vs[lane * 4], vs[lane * 4 + 1], vs[lane * 4 + 2], vs[lane * 4 + 3]);
        a4 += p[m] * v;
    }}
    part4[sg * 32 + lane] = a4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {{
        float o_ = 0.0f;
        const int l4 = t >> 2, c = t & 3;
        for (int j = 0; j < 32; ++j) o_ += part4[j * 32 + l4][c];
        o[{_ix('0', 'h * 128 + t')}] = half(o_ / sm);
    }}
"""
    return pro + body


def metal_gqa3_fused(bmax: int, ngen: int, nblk: int, H: int, KV: int, D: int, scale: float, eps: float, li: int,):
    assert D == 128
    key = ("gqa3f", bmax, ngen, nblk, H, KV, li)
    if key in KERNELS:
        return KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    G = H // KV

    def ref(qkv: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, cosv: torch.Tensor, sinv: torch.Tensor,
            kp: torch.Tensor, vp: torch.Tensor, kg: torch.Tensor, vg: torch.Tensor, kb: torch.Tensor, vb: torch.Tensor,
            plen: torch.Tensor, ngen_: torch.Tensor, nblk_: torch.Tensor) -> torch.Tensor:
        x = qkv.view(H + 2 * KV, D)
        qk = _rope(_rms(x[:H + KV], torch.cat([wq.float().expand(H, D), wk.float().expand(KV, D)]), eps),
                   cosv.view(D), sinv.view(D))
        q, k, v = qk[:H].float(), qk[H:].float(), x[H + KV:].float()
        dev = q.device
        valid = torch.cat([torch.arange(bmax, device=dev) < plen.reshape(1).to(dev),
                           torch.arange(ngen, device=dev) < ngen_.reshape(1).to(dev),
                           torch.arange(nblk, device=dev) < nblk_.reshape(1).to(dev),
                           torch.ones(1, dtype=torch.bool, device=dev)])
        K = torch.cat([kp[0, li].float(), kg[0, li].float(), kb[0, li].float(), k.unsqueeze(1)], 1).repeat_interleave(G, 0)
        V = torch.cat([vp[1, li].float(), vg[1, li].float(), vb[1, li].float(), v.unsqueeze(1)], 1).repeat_interleave(G, 0)
        s_ = (torch.matmul(q.unsqueeze(1), K.transpose(-1, -2)) * scale).masked_fill(~valid, float("-inf"))
        o = torch.matmul(torch.softmax(s_, -1), V).view(1, H * D)
        return torch.cat([o, k.reshape(1, KV * D), v.reshape(1, KV * D)], -1).half()

    src = (_gqa3f_src().replace("BMAX", str(bmax)).replace("NGEN", str(ngen)).replace("NBLK", str(nblk))
           .replace("GQ", str(G)).replace("HQ", str(H)).replace("KVH", str(KV)).replace("EPS", f"{eps:.9g}f")
           .replace("SCALE", f"{scale:.9g}f").replace("LI", str(li)))
    k = TorchMetalKernel(
        name=f"qwen3_gqa3f_b{bmax}_n{ngen}_k{nblk}_l{li}",
        input_names=["qkv", "wq", "wk", "cosv", "sinv", "kp", "vp", "kg", "vg", "kb", "vb", "plen", "ngen", "nblk"],
        result_names=["o"], src=src, torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    KERNELS[key] = k
    return k


class FastQ3Loop4ForCoreAI(nn.Module):
    """decode_q3, two-level loop (fast3.FastQ3Loop2ForCoreAI) with structural options:
      "fattn"  q/k RMSNorm + RoPE of the step's row inside the attention kernel (one kernel per layer)
    """

    def __init__(self, lm: FastQ3LM, bmax: int, max_new: int, eos: list[int], blk: int = 16,
                 nostop: bool = False, opts: set | None = None):
        super().__init__()
        assert max_new % blk == 0
        self.opts = set(opts or ())
        self.lm, self.BMAX, self.N, self.BLK, self.eos, self.nostop = lm, bmax, max_new, blk, list(eos), nostop
        L0 = lm.layers[0]
        self.H, self.KV, self.D = L0.H, L0.KV, L0.D
        H, KV, D = self.H, self.KV, self.D
        self.NG = max_new + blk
        self.register_buffer("arangeN", torch.arange(max_new, dtype=torch.int32))
        self.register_buffer("arangeW", torch.arange(REPEAT_WINDOW, dtype=torch.int32))
        self.register_buffer("arangeK", torch.arange(blk, dtype=torch.int32))
        self.register_buffer("arangeB", torch.arange(bmax, dtype=torch.int32))
        self.register_buffer("arangeG", torch.arange(max_new + blk, dtype=torch.int32))
        self.register_buffer("ones_h", torch.ones(1, lm.hidden, dtype=DT))
        self.register_buffer("a_grid", torch.tensor([1024 * H, 1, 1], dtype=torch.uint32))
        self.register_buffer("a_tg", torch.tensor([1024, 1, 1], dtype=torch.uint32))
        if "fattn" in self.opts:
            self._kerns = [metal_gqa3_fused(bmax, self.NG, blk, H, KV, D, L0.scale, lm.eps, li) for li in range(lm.L)]
            self.register_buffer("a_shape", torch.tensor([1, (H + 2 * KV) * D], dtype=torch.uint32))
            for li, layer in enumerate(lm.layers):
                self.register_buffer(f"wq{li}", layer.wqk[0].to(DT).clone())
                self.register_buffer(f"wk{li}", layer.wqk[H].to(DT).clone())
        else:
            self._kerns = [metal_gqa3(bmax, self.NG, blk, H, KV, D, L0.scale, li) for li in range(lm.L)]
            self.register_buffer("a_shape", torch.tensor([1, H, 1, D], dtype=torch.uint32))

    def _layer(self, li, layer, h, cos, sin, kv, g, blk, plen, ng, nb, bias=None):
        H, KV, D = self.H, self.KV, self.D
        if "fattn" in self.opts:
            x = layer.qkv(_rms(h, layer.w1, layer.eps))                                       # [1, (H+2KV)D]
            ok = self._kerns[li].torch_custom_op(x, getattr(self, f"wq{li}"), getattr(self, f"wk{li}"),
                                                 cos.reshape(D), sin.reshape(D), kv, kv, g, g, blk, blk,
                                                 plen, ng, nb, self.a_grid, self.a_tg, self.a_shape)
            o = ok[:, :H * D]
            kvn = ok[:, H * D:].reshape(2, KV, 1, D)
            k, v = kvn[0:1], kvn[1:2]
        else:
            if "nonorm1" in _EXP:
                x = layer.qkv(h).view(1, 1, H + 2 * KV, D)
            else:
                x = layer.qkv(_rms(h, layer.w1, layer.eps)).view(1, 1, H + 2 * KV, D)
            qk = x[:, :, :H + KV]
            if "noqknorm" not in _EXP:
                qk = _rms(qk, layer.wqk, layer.eps)
            qk = qk.transpose(1, 2)
            if "norope" not in _EXP:
                qk = _rope(qk, cos, sin)
            q, k, v = qk[:, :H], qk[:, H:], x[:, :, H + KV:].transpose(1, 2)
            if "noattn" in _EXP:
                o = q
            elif "mpsattn" in self.opts:
                G = H // KV
                qg = (q.reshape(KV, G, D) * layer.scale)
                s1 = torch.matmul(qg, kv[0, li].transpose(-1, -2)) + bias[0]
                s2 = torch.matmul(qg, g[0, li].transpose(-1, -2)) + bias[1]
                s3 = torch.matmul(qg, blk[0, li].transpose(-1, -2)) + bias[2]
                s4 = (qg * k.reshape(KV, 1, D)).sum(-1, keepdim=True)
                pr = torch.softmax(torch.cat([s1, s2, s3, s4], -1).float(), -1).to(DT)
                BM, NG, NB = kv.shape[3], g.shape[3], blk.shape[3]
                o = (torch.matmul(pr[..., :BM], kv[1, li]) + torch.matmul(pr[..., BM:BM + NG], g[1, li])
                     + torch.matmul(pr[..., BM + NG:BM + NG + NB], blk[1, li]) + pr[..., -1:] * v.reshape(KV, 1, D))
            else:
                o = self._kerns[li].torch_custom_op(q, kv, kv, g, g, blk, blk, k, v.contiguous(), plen, ng, nb,
                                                    self.a_grid, self.a_tg, self.a_shape)
        if "noo" in _EXP:
            h = h + o.reshape(1, H * D)[:, :h.shape[1]]
        else:
            h = h + layer.o(o.reshape(1, H * D))
        if "nomlp" in _EXP:
            return h, k, v
        if "nonorm2" in _EXP:
            g_, u = layer.gate_up(h).split(layer.inter, dim=-1)
            return h + layer.down(F.silu(g_) * u), k, v
        return layer.mlp(h), k, v

    def forward(self, first, plen, kv):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, N, W, B, H = lm.L, self.KV, self.D, self.N, REPEAT_WINDOW, self.BLK, self.H
        arange_n, arange_w, arange_k = self.arangeN, self.arangeW, self.arangeK
        lim = int(os.environ.get("Q3_STEPS", N))
        bias_p = torch.where(self.arangeB < plen, 0.0, -30000.0).to(DT).view(1, 1, self.BMAX)
        arange_g = self.arangeG

        def step(n, j, seq, g, blk):
            m = n + j
            pos = plen + m - 1
            tok = torch.gather(seq, 0, (m - 1).to(torch.int64)).to(torch.int64)
            h = (tok.to(DT).view(1, 1) * self.ones_h) if "noembed" in _EXP else lm.embed(tok)
            cos, sin = lm.rope(pos)
            ng = (n - 1).to(torch.int32)
            nb = j.to(torch.int32)
            if "mpsattn" in self.opts:
                bias = (bias_p, torch.where(arange_g < n - 1, 0.0, -30000.0).to(DT).view(1, 1, self.NG),
                        torch.where(arange_k < j, 0.0, -30000.0).to(DT).view(1, 1, B))
            else:
                bias = None
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                if "nolayers" in _EXP:
                    if li == 0:
                        k0 = (h[:, :KV * D] * cos.reshape(1, D).repeat(1, KV)).view(1, KV, 1, D)
                    nks.append(k0)
                    nvs.append(k0)
                    continue
                h, k, v = self._layer(li, layer, h, cos, sin, kv, g, blk, plen, ng, nb, bias)
                nks.append(k)
                nvs.append(v)
            if "nohead" in _EXP:
                nxt = (h[:, :1] > 0).to(torch.int32).view(1)
            elif isinstance(lm.lm_head, NibbleHead):
                nxt = lm.lm_head.fast(_rms(h, lm.wn, lm.eps), lm.emb_q, lm.emb_s).to(torch.int32)
            else:
                nxt = lm.head(h).to(torch.int32)
            if "noblk" in _EXP:
                blk = blk + nks[-1][:, :1, :1, :1].unsqueeze(0)
            else:
                new = torch.stack([torch.cat(nks, 0), torch.cat(nvs, 0)], 0)                     # [2, L, KV, 1, D]
                idx = j.view(1, 1, 1, 1, 1).expand(2, L, KV, 1, D).to(torch.int64)
                blk = blk.scatter(3, idx, new)
            seq = torch.where(arange_n == m, nxt, seq)
            if self.nostop or "norep" in _EXP:
                return seq, blk, torch.zeros(1, dtype=torch.int32, device=seq.device)
            win = torch.gather(seq, 0, torch.clamp(arange_w + (m - W), min=0).to(torch.int64))
            rep = ((win[1:] == win[:-1]).all() | (win[2:] == win[:-2]).all() | (win[3:] == win[:-3]).all())
            rep = rep.view(1) & (m >= W)
            return seq, blk, (_is_eos(nxt, self.eos) | rep).to(torch.int32)

        def ocond(n, stop, seq, g):
            return ((n < lim) & (stop == 0)).any()

        def obody(n, stop, seq, g):

            def icond(j, istop, iseq, blk):
                return ((j < B) & (n + j < lim) & (istop == 0)).any()

            def ibody(j, istop, iseq, blk):
                iseq, blk, s_ = step(n, j, iseq, g, blk)
                return j + 1, s_, iseq, blk

            blk0 = torch.zeros(2, L, KV, B, D, dtype=DT, device=seq.device)
            j, istop, seq, blk = while_loop(icond, ibody, (torch.zeros(1, dtype=torch.int32, device=seq.device),
                                                           stop.clone(), seq.clone(), blk0))
            if "nofold" in _EXP:
                g = g + blk[:, :, :, :1, :1].sum()
            else:
                idx = ((n - 1) + arange_k).view(1, 1, 1, B, 1).expand(2, L, KV, B, D).to(torch.int64)
                g = g.scatter(3, idx, blk)
            return n + j, istop.clone(), seq.clone(), g

        dev = first.device
        seq0 = torch.where(arange_n == 0, first, torch.zeros(N, dtype=torch.int32, device=dev))
        stop0 = torch.zeros(1, dtype=torch.int32, device=dev) if self.nostop else _is_eos(first, self.eos).to(torch.int32)
        init = (torch.ones(1, dtype=torch.int32, device=dev), stop0, seq0,
                torch.zeros(2, L, KV, self.NG, D, dtype=DT, device=dev))
        n, _, seq, _ = while_loop(ocond, obody, init)
        return seq, n


# ---------------------------------------------------------------- 6-bit weights as int4 + int2
# Core AI's GPU quantized matmul takes symmetric int8 / int4 / int2 blocks (one fp16 scale per 32 input
# channels). A 6-bit symmetric weight q6 in [-30, 29] (scale s = absmax / 29 per block) splits exactly into
# q6 = 4 * hi + lo with hi = floor((q6 + 2) / 4) in [-7, 7] (int4, scale 4 s) and lo in [-2, 1] (int2,
# scale s): the Linear becomes two quantized GEMVs over the same input, 6 bits per weight read.

class SplitLinear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        dt = lin.weight.dtype
        self.hi = nn.Linear(lin.in_features, lin.out_features, bias=lin.bias is not None, dtype=dt)
        self.lo = nn.Linear(lin.in_features, lin.out_features, bias=False, dtype=dt)
        with torch.no_grad():
            self.hi.weight.copy_(lin.weight)
            self.lo.weight.copy_(lin.weight)
            if lin.bias is not None:
                self.hi.bias.copy_(lin.bias)
        self.register_buffer("w_src", lin.weight.detach().float().clone(), persistent=False)

    def forward(self, x):
        return self.hi(x) + self.lo(x)


def int6_parts(w: torch.Tensor, block: int = 32, qmax: int = 29):
    """w [R, C] -> (hi int8 [R, C] in [-7, 7], lo int8 [R, C] in [-2, 1], s [R, C / block] f32)."""
    R, C = w.shape
    b = w.float().view(R, C // block, block)
    s = b.abs().amax(-1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(b / s).clamp(-qmax - 1, qmax)
    hi = torch.floor((q + 2) / 4)
    lo = q - 4 * hi
    assert hi.min() >= -8 and hi.max() <= 7 and lo.min() >= -2 and lo.max() <= 1
    return hi.view(R, C).to(torch.int8), lo.view(R, C).to(torch.int8), s.squeeze(-1)


def split_int6(lm: FastQ3LM, groups: list[str], layers: range, head: bool) -> list[str]:
    """Replace the chosen fp16 Linears by SplitLinear (before quantization); returns their module names."""
    names = []
    for li in layers:
        for g in groups:
            setattr(lm.layers[li], g, SplitLinear(getattr(lm.layers[li], g)))
            names.append(f"layers.{li}.{g}")
    if head:
        lm.lm_head = SplitLinear(lm.lm_head)
        names.append("lm_head")
    return names


def quantize_lm(lm: FastQ3LM, example: tuple, block: int = 32, dtype=torch.int8, qscheme: str = "symmetric") -> FastQ3LM:
    """int8-b32 on every plain Linear; SplitLinear halves as int4 (hi) / int2 (lo), then the exact
    6-bit decomposition written into their quantized data and scales."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    from .fast import Q3StepProbe

    def mcfg(dt, qs="symmetric", blk=None):
        spec = QuantizationSpec(dtype=dt, qscheme=QuantizationScheme(qs),
                                granularity=PerBlockGranularity(axis=None, block_size=blk or block))
        return ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None, op_state_spec={"weight": spec})

    probe = Q3StepProbe(lm).eval()
    cfg = QuantizerConfig(global_config=mcfg(dtype, qscheme), execution_mode=ExecutionMode.EAGER)
    splits = {}
    for n, m in probe.named_modules():
        if isinstance(m, SplitLinear):
            splits[n] = m
            cfg.set_module_name(n + ".hi", mcfg(torch.int4))
            cfg.set_module_name(n + ".lo", mcfg(torch.int2))
        elif isinstance(m, NibbleHead):
            cfg.set_module_name(n + ".hi", mcfg(torch.int4, blk=32))
            cfg.set_module_name(n + ".lo", mcfg(torch.int4, blk=32))
        elif n and not list(m.children()) and not isinstance(m, nn.Linear):
            cfg.set_module_name(n, None)
    q = Quantizer(probe, cfg)
    q.prepare(example)
    out = q.finalize()
    probe = out if out is not None else probe
    for n, m in probe.named_modules():
        if isinstance(m, NibbleHead):
            m.write_quantized()
        if isinstance(m, SplitLinear):
            hi, lo, s = int6_parts(m.w_src, block)
            for lin, data, sc in ((m.hi, hi, 4 * s), (m.lo, lo, s)):
                p = lin.parametrizations.weight[0]
                with torch.no_grad():
                    p.quantized_data.copy_(data.to(p.quantized_data.dtype))
                    p.scale.copy_(sc.view(p.scale.shape).to(p.scale.dtype))
    return probe.lm


def _patch_subbyte_2_4():
    """fast._patch_subbyte_in_loops for int2 as well: int8 `quantized_data` constants whose values all
    fit [-2, 1] become packed 2-bit, those that fit [-8, 7] packed 4-bit (int8 weights always reach
    |q| = 127 in every block, int4 hi parts reach |q| = 7, so the range tests cannot misfire)."""
    import coreai_torch.converter as C
    from coreai_torch._compression._intx import IntxTensor

    if getattr(C.inject_subbyte_tensors, "_voixful_patched24", False):
        return
    orig = C.inject_subbyte_tensors

    def patched(program):
        orig(program)
        from coreai_torch._compression._intx import UintxTensor
        for name, t in list(program.state_dict.items()):
            if (os.environ.get("Q3_U6") and name.endswith(("quantized_data", "zero_point")) and type(t) is torch.Tensor
                    and t.dtype == torch.uint8 and t.numel() and int(t.max()) <= 63):
                program.state_dict[name] = UintxTensor.from_unpacked(t, 6)
                continue
            if name.endswith("quantized_data") and type(t) is torch.Tensor and t.dtype == torch.int8 and t.numel():
                lo_, hi_ = int(t.min()), int(t.max())
                nb = 2 if (lo_ >= -2 and hi_ <= 1) else 4 if (lo_ >= -8 and hi_ <= 7) else 0
                if nb:
                    program.state_dict[name] = IntxTensor.from_unpacked(t, nb)
                    zp = name[: -len("quantized_data")] + "zero_point"
                    z = program.state_dict.get(zp)
                    if z is not None and type(z) is torch.Tensor and z.dtype == torch.int8:
                        program.state_dict[zp] = IntxTensor.from_unpacked(z, nb)
        return program

    patched._voixful_patched24 = True
    C.inject_subbyte_tensors = patched


# ---------------------------------------------------------------- lm_head: exact argmax from half the bytes
# The int8 head (symmetric, one scale s per 32 input channels, q in [-127, 127]; the same rows as the tied
# int8 embedding table) splits exactly into q = 16 * hi + lo + 8 with hi = floor(q / 16) in [-8, 7] and
# lo = q - 16 hi - 8 in [-8, 7] (both int4). Logits = P + R with
#   P = (16 s * hi) . x + 8 * sum_b s_b * sum(x_b)          (an int4 GEMV + a [V, 32] x [32] GEMV of the scales)
#   R = (s * lo) . x,  |R_r| <= sum_b ||s_b lo_rb||_2 ||x_b||_2 =: B_r  (Cauchy-Schwarz per 32-channel block;
#                                                                     C[r, b] = ||s_b lo_rb||_2 is a constant)
# so U = P + B bounds every logit from above. The step takes the K rows of largest U, computes their exact int8
# logits from the int8 embedding rows, and accepts the best when it beats U of the (K+1)-th row by a margin
# that covers fp16 rounding; otherwise (a few % of steps) it adds R for every row: argmax(P + R). Either way
# the token is the argmax of the int8 head.

class NibbleHead(nn.Module):
    def __init__(self, emb_q: torch.Tensor, emb_s: torch.Tensor, k: int = 256, margin: float = 0.25):
        super().__init__()
        V, d = emb_q.shape
        self.V, self.d, self.K, self.margin = V, d, k, margin
        q = emb_q.float().view(V, d // 32, 32)
        s = emb_s.float().unsqueeze(-1)                                                        # fp16 values
        hi = torch.floor(q / 16)
        lo = q - 16 * hi - 8
        assert hi.min() >= -8 and hi.max() <= 7 and lo.min() >= -8 and lo.max() <= 7
        self._parts = (hi.view(V, d).to(torch.int8), lo.view(V, d).to(torch.int8), s.squeeze(-1))
        self.register_buffer("cblk", ((lo * s).norm(dim=-1) * 1.002).to(DT).clone())     # [V, d / 32]
        self.register_buffer("s8", (8 * emb_s.float()).to(DT).clone())                    # [V, d / 32]
        self.hi = nn.Linear(d, V, bias=False, dtype=DT)
        self.lo = nn.Linear(d, V, bias=False, dtype=DT)
        with torch.no_grad():
            self.hi.weight.copy_((16 * hi * s).view(V, d))
            self.lo.weight.copy_((lo * s).view(V, d))

    def write_quantized(self):
        hi, lo, s = self._parts
        for lin, data, sc in ((self.hi, hi, 16 * s), (self.lo, lo, s)):
            p = lin.parametrizations.weight[0]
            with torch.no_grad():
                p.quantized_data.copy_(data.to(p.quantized_data.dtype))
                p.scale.copy_(sc.view(p.scale.shape).to(p.scale.dtype))

    def _p(self, x):
        xs = x.float().view(-1, self.d // 32, 32).sum(-1).to(DT)                               # [n, 32]
        return self.hi(x) + torch.matmul(xs, self.s8.transpose(0, 1))

    def forward(self, x):
        """the int8 logits (prefill and the quantization probe)"""
        return self._p(x) + self.lo(x)

    def fast(self, x, emb_q, emb_s):
        """x [1, d] (normed) -> [1] int64; the certified two-stage argmax (see above)."""
        K = self.K
        P = self._p(x)                                                                         # [1, V]
        xb = x.float().view(self.d // 32, 32).pow(2).sum(-1).sqrt().to(DT).view(1, -1)          # [1, 32]
        U = P + torch.matmul(xb, self.cblk.transpose(0, 1))
        vU, iU = torch.topk(U, K + 1, dim=-1)                                                  # [1, K+1]
        cand = iU[0, :K]
        rows = emb_q.index_select(0, cand).to(DT).view(K, -1, 32) * emb_s.index_select(0, cand).unsqueeze(-1)
        ex = torch.matmul(rows.view(K, self.d).float(), x.float().view(self.d, 1)).view(1, K)  # exact int8 logits
        j = torch.argmax(ex, dim=-1)                                                           # [1]
        best = torch.gather(ex, 1, j.view(1, 1)).view(1)
        ok = (best >= vU[0, K:].float() + self.margin)
        if "forcefast" in _EXP:
            ok = best > -1e30
        if "forcefull" in _EXP:
            ok = best < -1e30
        win = torch.gather(cand, 0, j)
        return torch.cond(ok.any(), lambda xx, w: w.clone(),
                          lambda xx, w: torch.argmax(self._p(xx) + self.lo(xx), dim=-1).view(1), (x, win))


def use_nibble_head(lm: FastQ3LM, k: int = 256, margin: float = 0.25) -> None:
    """lm_head -> NibbleHead (before quantize_lm), built from the tied int8 embedding table: the head's int8
    rows ARE lm.emb_q / lm.emb_s (upstream ties embed_tokens and lm_head)."""
    lm.lm_head = NibbleHead(lm.emb_q, lm.emb_s, k, margin)
