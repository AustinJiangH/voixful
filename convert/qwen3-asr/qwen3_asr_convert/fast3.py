"""Qwen3-ASR v3 decode graphs (`--graph v3`): right-sized prefill, ONE decode loop.

  prefill_q3_<W>(audio_embeds [1, S_W, hidden] f16, rows [1] i32)
        -> first [1] i32, plen [1] i32, kv [2, L, KV, BMAX, D] f16
     the prompt [pre ; audio[:rows] ; post] for window W (B_W rows), one causal pass,
     K/V padded with zero rows to BMAX (the largest window's prompt length).
  decode_q3(first [1] i32, plen [1] i32, kv [2, L, KV, BMAX, D] f16) -> seq [N] i32, n [1] i32
     the greedy decode as ONE in-graph `while_loop` (the MPSGraph WhileOpHandler load
     crash rule: one loop function per asset, few loop-carried values).

A step's self-attention is one custom Metal kernel per layer (`metal_gqa_attn`): it reads
the valid prompt rows (< plen) and the valid generated rows (< n - 1) straight out of the
[2, L, KV, *, D] tensors plus the step's own new row, so nothing is sliced, masked or
concatenated. The loop carries the generated rows as one stacked [2, L, KV, N, D] tensor.
Weights as in v2 (fast.py): int8, one scale per 32 input channels.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

from .fast import DT, REPEAT_WINDOW, FastQ3LM, _rms

_EXP = set(filter(None, os.environ.get("Q3_EXP", "").split(",")))   # microbenchmark ablations only

# Metal 4 `tensor` element access is innermost-first (t[d, m, h, l] for torch [l, h, m, d]).


def _ix(*idx):
    return ", ".join(reversed(idx))


# one threadgroup of 1024 threads (32 simdgroups) per query head; D == 128 (4 dims per lane)
_GQA_SRC = f"""
    const int h = int(tg.x);
    const int kh = h / GQ;
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    const int np = min(int(plen[{_ix('0')}]), BMAX);
    const int ng = min(int(ngen[{_ix('0')}]), NGEN);
    const int tot = np + ng + 1;
    threadgroup float p[BMAX + NGEN + 1];
    threadgroup float red[32];
    threadgroup float part[8 * 128];
    float q0 = float(q[{_ix('0', 'h', '0', 'lane')}]);
    float q1 = float(q[{_ix('0', 'h', '0', 'lane + 32')}]);
    float q2 = float(q[{_ix('0', 'h', '0', 'lane + 64')}]);
    float q3 = float(q[{_ix('0', 'h', '0', 'lane + 96')}]);
    float mloc = -INFINITY;
    for (int m = sg; m < tot; m += 32) {{
        float a;
        if (m < np) {{
            a = q0 * float(kp[{_ix('0', 'LI', 'kh', 'm', 'lane')}]) + q1 * float(kp[{_ix('0', 'LI', 'kh', 'm', 'lane + 32')}])
              + q2 * float(kp[{_ix('0', 'LI', 'kh', 'm', 'lane + 64')}]) + q3 * float(kp[{_ix('0', 'LI', 'kh', 'm', 'lane + 96')}]);
        }} else if (m < np + ng) {{
            const int g = m - np;
            a = q0 * float(kg[{_ix('0', 'LI', 'kh', 'g', 'lane')}]) + q1 * float(kg[{_ix('0', 'LI', 'kh', 'g', 'lane + 32')}])
              + q2 * float(kg[{_ix('0', 'LI', 'kh', 'g', 'lane + 64')}]) + q3 * float(kg[{_ix('0', 'LI', 'kh', 'g', 'lane + 96')}]);
        }} else {{
            a = q0 * float(kn[{_ix('0', 'kh', '0', 'lane')}]) + q1 * float(kn[{_ix('0', 'kh', '0', 'lane + 32')}])
              + q2 * float(kn[{_ix('0', 'kh', '0', 'lane + 64')}]) + q3 * float(kn[{_ix('0', 'kh', '0', 'lane + 96')}]);
        }}
        a = simd_sum(a) * SCALE;
        if (lane == 0) p[m] = a;
        mloc = max(mloc, a);
    }}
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
    const int d = t & 127;
    const int pr = t >> 7;
    float acc = 0.0f;
    for (int m = pr; m < np; m += 8)
        acc += p[m] * float(vp[{_ix('1', 'LI', 'kh', 'm', 'd')}]);
    for (int m = np + pr; m < np + ng; m += 8)
        acc += p[m] * float(vg[{_ix('1', 'LI', 'kh', 'm - np', 'd')}]);
    if (pr == 0) acc += p[np + ng] * float(vn[{_ix('0', 'kh', '0', 'd')}]);
    part[pr * 128 + d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {{
        float o_ = 0.0f;
        for (int j = 0; j < 8; ++j) o_ += part[j * 128 + t];
        o[{_ix('0', 'h', '0', 't')}] = half(o_ / sm);
    }}
"""

_PV32 = f"""
    // PV: 32 partitions (one per simdgroup) x 4 dims per lane
    float4 a4 = float4(0.0f);
    for (int m = sg; m < tot; m += 32) {{
        const float pm = p[m];
        float4 v4;
        if (m < np) {{
            v4 = float4(float(vp[{_ix('1', 'LI', 'kh', 'm', 'lane * 4')}]), float(vp[{_ix('1', 'LI', 'kh', 'm', 'lane * 4 + 1')}]),
                        float(vp[{_ix('1', 'LI', 'kh', 'm', 'lane * 4 + 2')}]), float(vp[{_ix('1', 'LI', 'kh', 'm', 'lane * 4 + 3')}]));
        }} else if (m < np + ng) {{
            v4 = float4(float(vg[{_ix('1', 'LI', 'kh', 'm - np', 'lane * 4')}]), float(vg[{_ix('1', 'LI', 'kh', 'm - np', 'lane * 4 + 1')}]),
                        float(vg[{_ix('1', 'LI', 'kh', 'm - np', 'lane * 4 + 2')}]), float(vg[{_ix('1', 'LI', 'kh', 'm - np', 'lane * 4 + 3')}]));
        }} else {{
            v4 = float4(float(vn[{_ix('0', 'kh', '0', 'lane * 4')}]), float(vn[{_ix('0', 'kh', '0', 'lane * 4 + 1')}]),
                        float(vn[{_ix('0', 'kh', '0', 'lane * 4 + 2')}]), float(vn[{_ix('0', 'kh', '0', 'lane * 4 + 3')}]));
        }}
        a4 += pm * v4;
    }}
    part4[sg * 32 + lane] = a4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {{
        float o_ = 0.0f;
        const int l4 = t >> 2, c = t & 3;
        for (int j = 0; j < 32; ++j) o_ += part4[j * 32 + l4][c];
        o[{_ix('0', 'h', '0', 't')}] = half(o_ / sm);
    }}
"""
_GQA2_SRC = (_GQA_SRC[:_GQA_SRC.index("    const int d = t & 127;")] + _PV32).replace(
    "threadgroup float part[8 * 128];", "threadgroup float4 part4[32 * 32];")

KERNELS: dict = {}


def metal_gqa_attn(bmax: int, ngen: int, H: int, KV: int, D: int, scale: float, li: int, pv32: bool = False):
    """Decode self-attention of layer `li` for one token: q [1, H, 1, D] against the
    prompt rows kv[0/1, li, :, :plen] ([2, L, KV, BMAX, D] tensor `kp`/`vp` = same tensor),
    the generated rows g[0/1, li, :, :ngen] ([2, L, KV, NGEN, D]) and the own row kn/vn
    [1, KV, 1, D] -> o [1, H, 1, D] f16."""
    assert D == 128
    key = ("gqa", bmax, ngen, H, KV, li, pv32)
    if key in KERNELS:
        return KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    G = H // KV

    def ref(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kg: torch.Tensor, vg: torch.Tensor,
            kn: torch.Tensor, vn: torch.Tensor, plen: torch.Tensor, ngen_: torch.Tensor) -> torch.Tensor:
        dev = q.device
        valid = torch.cat([torch.arange(bmax, device=dev) < plen.reshape(1).to(dev),
                           torch.arange(ngen, device=dev) < ngen_.reshape(1).to(dev),
                           torch.ones(1, dtype=torch.bool, device=dev)])
        K = torch.cat([kp[0, li], kg[0, li], kn[0]], dim=1).float().repeat_interleave(G, 0)       # [H, T, D]
        V = torch.cat([vp[1, li], vg[1, li], vn[0]], dim=1).float().repeat_interleave(G, 0)
        s_ = (torch.matmul(q[0].float(), K.transpose(-1, -2)) * scale).masked_fill(~valid, float("-inf"))
        return torch.matmul(torch.softmax(s_, -1), V).unsqueeze(0).to(torch.float16)

    src = ((_GQA2_SRC if pv32 else _GQA_SRC).replace("BMAX", str(bmax)).replace("NGEN", str(ngen)).replace("GQ", str(G))
           .replace("SCALE", f"{scale:.9g}f").replace("LI", str(li)))
    k = TorchMetalKernel(
        name=f"qwen3_gqa{'2' if pv32 else ''}_b{bmax}_n{ngen}_l{li}",
        input_names=["q", "kp", "vp", "kg", "vg", "kn", "vn", "plen", "ngen"],
        result_names=["o"], src=src, torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    KERNELS[key] = k
    return k



# The same attention with the q/k RMSNorm and RoPE of the step's own row fused in: input
# the raw qkv GEMV output [1, (H + 2 KV) * D]; outputs o [1, H * D] and the own (normed,
# rotated) k and v rows kvn [2, KV, D] (written by the first query head of each group).
_GQAF_PRO = f"""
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
        if (t < 128) qs[d] = val * r * wgt; else ks[d] = val * r * wgt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rot = 0.0f;
    if (t < 256) {{
        const int d = t & 127;
        threadgroup float* src = t < 128 ? qs : ks;
        const float other = d < 64 ? -src[d + 64] : src[d - 64];
        rot = src[d] * float(cosv[{_ix('d')}]) + other * float(sinv[{_ix('d')}]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) qs[t] = rot; else if (t < 256) ks[t - 128] = rot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (h % GQ == 0 && t < 128) {{
        o[{_ix('0', '(HQ + kh) * 128 + t')}] = half(ks[t]);
        o[{_ix('0', '(HQ + KVH + kh) * 128 + t')}] = half(vs[t]);
    }}
"""


def _gqaf_src():
    body = _GQA_SRC
    body = body[body.index("    const int np"):]
    body = (body.replace(f"float q0 = float(q[{_ix('0', 'h', '0', 'lane')}]);", "float q0 = qs[lane];")
            .replace(f"float q1 = float(q[{_ix('0', 'h', '0', 'lane + 32')}]);", "float q1 = qs[lane + 32];")
            .replace(f"float q2 = float(q[{_ix('0', 'h', '0', 'lane + 64')}]);", "float q2 = qs[lane + 64];")
            .replace(f"float q3 = float(q[{_ix('0', 'h', '0', 'lane + 96')}]);", "float q3 = qs[lane + 96];"))
    own_k = (f"a = q0 * float(kn[{_ix('0', 'kh', '0', 'lane')}]) + q1 * float(kn[{_ix('0', 'kh', '0', 'lane + 32')}])\n"
             f"              + q2 * float(kn[{_ix('0', 'kh', '0', 'lane + 64')}]) + q3 * float(kn[{_ix('0', 'kh', '0', 'lane + 96')}]);")
    assert own_k in body
    body = body.replace(own_k, "a = q0 * ks[lane] + q1 * ks[lane + 32] + q2 * ks[lane + 64] + q3 * ks[lane + 96];")
    own_v = f"float(vn[{_ix('0', 'kh', '0', 'd')}])"
    assert own_v in body
    body = body.replace(own_v, "vs[d]")
    out = f"o[{_ix('0', 'h', '0', 't')}] = half(o_ / sm);"
    assert out in body
    body = body.replace(out, f"o[{_ix('0', 'h * 128 + t')}] = half(o_ / sm);")
    return _GQAF_PRO + body


def metal_gqa_fused(bmax: int, ngen: int, H: int, KV: int, D: int, scale: float, eps: float, li: int):
    assert D == 128
    key = ("gqaf", bmax, ngen, H, KV, li)
    if key in KERNELS:
        return KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    G = H // KV

    def ref(qkv: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, cosv: torch.Tensor, sinv: torch.Tensor,
            kp: torch.Tensor, vp: torch.Tensor, kg: torch.Tensor, vg: torch.Tensor,
            plen: torch.Tensor, ngen_: torch.Tensor) -> torch.Tensor:
        x = qkv.float().view(H + 2 * KV, D)
        def nr(y, w):
            return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()
        def rope(y):
            return y * cosv.float() + torch.cat([-y[:, 64:], y[:, :64]], -1) * sinv.float()
        q = rope(nr(x[:H], wq))
        k = rope(nr(x[H:H + KV], wk))
        v = x[H + KV:]
        dev = q.device
        valid = torch.cat([torch.arange(bmax, device=dev) < plen.reshape(1).to(dev),
                           torch.arange(ngen, device=dev) < ngen_.reshape(1).to(dev),
                           torch.ones(1, dtype=torch.bool, device=dev)])
        K = torch.cat([kp[0, li].float(), kg[0, li].float(), k.unsqueeze(1)], dim=1).repeat_interleave(G, 0)
        V = torch.cat([vp[1, li].float(), vg[1, li].float(), v.unsqueeze(1)], dim=1).repeat_interleave(G, 0)
        s_ = (torch.matmul(q.unsqueeze(1), K.transpose(-1, -2)) * scale).masked_fill(~valid, float("-inf"))
        o = torch.matmul(torch.softmax(s_, -1), V).view(1, H * D)
        return torch.cat([o, k.reshape(1, KV * D), v.reshape(1, KV * D)], -1).half()

    src = (_gqaf_src().replace("BMAX", str(bmax)).replace("NGEN", str(ngen)).replace("GQ", str(G))
           .replace("HQ", str(H)).replace("KVH", str(KV)).replace("EPS", f"{eps:.9g}f")
           .replace("SCALE", f"{scale:.9g}f").replace("LI", str(li)))
    k = TorchMetalKernel(
        name=f"qwen3_gqaf_b{bmax}_n{ngen}_l{li}",
        input_names=["qkv", "wq", "wk", "cosv", "sinv", "kp", "vp", "kg", "vg", "plen", "ngen"],
        result_names=["o"], src=src, torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    KERNELS[key] = k
    return k


# ---------------------------------------------------------------- int8 GEMV kernels
# y[r] = (res[r] +) sum_c W[r, c] * s[r, c / 32] * x'[c] with an optional prologue on x:
#   "norm":   x' = x * rsqrt(mean(x^2) + eps) * nw        (RMSNorm fused into the GEMV)
#   "swiglu": x' = silu(x[:C]) * x[C:]                     (the MLP gate fused into down)
# W is the int8 [R, C] tensor ("i8", one byte per element access) or the same bytes as
# int32 [R, C / 4] ("p32", 4 weights per access). One threadgroup = 8 simdgroups x RPS rows.

_GEMV_SRC = """
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    threadgroup float4 xs[C4];
    threadgroup float red[8];
    PROLOGUE
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int r0 = (int(tg.x) * 8 + sg) * RPS;
    float acc[RPS];
    for (int i = 0; i < RPS; ++i) acc[i] = 0.0f;
    for (int c4 = lane; c4 < C4; c4 += 32) {
        const float4 xv = xs[c4];
        for (int i = 0; i < RPS; ++i) {
            const int r = min(r0 + i, ROWS - 1);
            LOADW
            acc[i] += dot(wv, xv) * float(s[IX_S]);
        }
    }
    STORE
"""

_STORE = {
    "y": """
    for (int i = 0; i < RPS; ++i) {
        const float v = simd_sum(acc[i]);
        if (lane == 0 && r0 + i < ROWS) y[IX_Y] = half(v EPI);
    }""",
    # per threadgroup (max logit, its row) -> y [NTG, 2] f32; first index wins ties (torch.argmax)
    "argmax": """
    threadgroup float bv[8];
    threadgroup int bi[8];
    float best = -INFINITY;
    int bidx = 0;
    for (int i = 0; i < RPS; ++i) {
        const float v = simd_sum(acc[i]);
        if (r0 + i < ROWS && v > best) { best = v; bidx = r0 + i; }
    }
    if (lane == 0) { bv[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        for (int j = 1; j < 8; ++j) if (bv[j] > best) { best = bv[j]; bidx = bi[j]; }
        y[IX_A0] = best;
        y[IX_A1] = float(bidx);
    }""",
}

_PRO = {
    "none": """
    for (int c4 = t; c4 < C4; c4 += 256)
        xs[c4] = float4(float(x[IX_X0]), float(x[IX_X1]), float(x[IX_X2]), float(x[IX_X3]));""",
    "norm": """
    float ss = 0.0f;
    for (int c = t; c < C4 * 4; c += 256) { const float v = float(x[IX_XC]); ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int j = 0; j < 8; ++j) tot += red[j];
    const float rn = rsqrt(tot / float(C4 * 4) + EPS);
    for (int c4 = t; c4 < C4; c4 += 256)
        xs[c4] = float4(float(x[IX_X0]) * nw[IX_N0], float(x[IX_X1]) * nw[IX_N1],
                        float(x[IX_X2]) * nw[IX_N2], float(x[IX_X3]) * nw[IX_N3]) * rn;""",
    "swiglu": """
    for (int c4 = t; c4 < C4; c4 += 256) {
        float4 a = float4(float(x[IX_X0]), float(x[IX_X1]), float(x[IX_X2]), float(x[IX_X3]));
        float4 b = float4(float(x[IX_U0]), float(x[IX_U1]), float(x[IX_U2]), float(x[IX_U3]));
        xs[c4] = a / (1.0f + exp(-a)) * b;
    }""",
}

_LOADW = {
    "i8": "const float4 wv = float4(float(w[IX_W0]), float(w[IX_W1]), float(w[IX_W2]), float(w[IX_W3]));",
    "p32": "const int pk = w[IX_P]; const float4 wv = float4(float((pk << 24) >> 24), float((pk << 16) >> 24), float((pk << 8) >> 24), float(pk >> 24));",
}


def _gemv_src(R, C, wmode, pro, epi, rps, eps):
    sub = {
        "PROLOGUE": _PRO[pro], "LOADW": _LOADW[wmode], "STORE": _STORE["argmax" if epi == "argmax" else "y"],
        "EPI": "+ float(res[IX_Y])" if epi == "res" else "", "IX_A0": _ix("int(tg.x)", "0"), "IX_A1": _ix("int(tg.x)", "1"),
        "IX_S": _ix("r", "(c4 >> 3)"), "IX_Y": _ix("0", "r0 + i"), "IX_P": _ix("r", "c4"),
        "IX_XC": _ix("0", "c"),
    }
    for j in range(4):
        sub[f"IX_X{j}"] = _ix("0", f"c4 * 4 + {j}")
        sub[f"IX_U{j}"] = _ix("0", f"C4 * 4 + c4 * 4 + {j}")
        sub[f"IX_N{j}"] = _ix(f"c4 * 4 + {j}")
        sub[f"IX_W{j}"] = _ix("r", f"c4 * 4 + {j}")
    src = _GEMV_SRC
    for k, v in sub.items():
        src = src.replace(k, v)
    for k, v in sub.items():          # PROLOGUE / LOADW bring their own IX_* names
        src = src.replace(k, v)
    return (src.replace("C4", str(C // 4)).replace("ROWS", str(R)).replace("RPS", str(rps))
            .replace("EPS", f"{eps:.9g}f"))


def metal_qgemv(R: int, C: int, wmode: str = "i8", pro: str = "none", epi: str = "none", rps: int = 4,
                eps: float = 1e-6):
    assert C % 32 == 0
    key = ("gemv", R, C, wmode, pro, epi, rps)
    if key in KERNELS:
        return KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    def deq(w, s_):
        wi = w if wmode == "i8" else w.contiguous().view(torch.int8).view(R, C)
        return (wi.float().view(R, C // 32, 32) * s_.float().unsqueeze(-1)).view(R, C)

    def pre(x, nw=None):
        xf = x.float()
        if pro == "norm":
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * nw.float()
        elif pro == "swiglu":
            xf = F.silu(xf[:, :C]) * xf[:, C:]
        return xf

    names = ["x", "w", "s"] + (["nw"] if pro == "norm" else []) + (["res"] if epi == "res" else [])
    if epi == "argmax":
        ntg = -(-R // (8 * rps))
        def ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
            y_ = pre(x, nw) @ deq(w, s).T                                                       # [1, R]
            y_ = F.pad(y_, (0, ntg * 8 * rps - R), value=float("-inf")).view(ntg, 8 * rps)
            mx, ix = y_.max(-1)
            ix = ix + torch.arange(ntg, device=ix.device) * (8 * rps)
            return torch.stack([mx, ix.float()], -1)
    elif pro == "norm" and epi == "res":
        def ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, nw: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
            return (pre(x, nw) @ deq(w, s).T + res.float()).half()
    elif pro == "norm":
        def ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, nw: torch.Tensor) -> torch.Tensor:
            return (pre(x, nw) @ deq(w, s).T).half()
    elif epi == "res":
        def ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
            return (pre(x) @ deq(w, s).T + res.float()).half()
    else:
        def ref(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            return (pre(x) @ deq(w, s).T).half()

    k = TorchMetalKernel(
        name=f"q3_gemv_{wmode}_{pro}_{epi}_r{R}_c{C}_p{rps}", input_names=names, result_names=["y"],
        src=_gemv_src(R, C, wmode, pro, epi, rps, eps), torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    ntg = -(-R // (8 * rps))
    k._dispatch = (torch.tensor([256 * ntg, 1, 1], dtype=torch.uint32), torch.tensor([256, 1, 1], dtype=torch.uint32),
                   torch.tensor([ntg, 2] if epi == "argmax" else [1, R], dtype=torch.uint32))
    KERNELS[key] = k
    return k


def qparts(lin: nn.Module):
    """(int8 [R, C], fp16 scales [R, C / 32]) of a coreai-opt int8-b32 Linear."""
    p = lin.parametrizations.weight[0]
    return p.quantized_data, p.scale


def _copy_kernel():
    """o = q (one threadgroup of 1024 threads per head; microbenchmarks of the kernel launch cost)."""
    if "copy" in KERNELS:
        return KERNELS["copy"]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    def ref(q: torch.Tensor) -> torch.Tensor:
        return q.clone()

    src = f"""
    const int h = int(tg.x); const int t = int(tid.x);
    if (t < 128) o[{_ix('0', 'h', '0', 't')}] = q[{_ix('0', 'h', '0', 't')}];
"""
    k = TorchMetalKernel(name="q3_copy", input_names=["q"], result_names=["o"], src=src, torch_defn=ref,
                         metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                                       MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    KERNELS["copy"] = k
    return k


def _is_eos(t, eos):
    r = t == eos[0]
    for e in eos[1:]:
        r = r | (t == e)
    return r


class FastQ3PrefillForCoreAI(nn.Module):
    """prefill_q3_<W>: see the module docstring."""

    def __init__(self, lm: FastQ3LM, audio_rows: int, pre_ids: list[int], post_ids: list[int], bmax: int):
        super().__init__()
        self.lm = lm
        self.R, self.Pn, self.Qn = audio_rows, len(pre_ids), len(post_ids)
        self.B = self.Pn + self.R + self.Qn
        self.BMAX = bmax
        assert self.B <= bmax
        self.register_buffer("pre_ids", torch.tensor(pre_ids, dtype=torch.int64))
        self.register_buffer("post_ids", torch.tensor(post_ids, dtype=torch.int64))
        self.register_buffer("arangeB", torch.arange(self.B, dtype=torch.int32))
        self.register_buffer("causal", torch.ones(self.B, self.B, dtype=torch.bool).tril().view(1, 1, self.B, self.B))

    def forward(self, audio_embeds, rows):
        lm = self.lm
        Pn, R, B = self.Pn, self.R, self.B
        src = torch.cat([lm.embed(self.pre_ids), audio_embeds[0].to(DT), lm.embed(self.post_ids)], dim=0)
        idx = torch.where(self.arangeB < Pn + rows, self.arangeB, self.arangeB + (R - rows))
        idx = torch.clamp(idx, max=B - 1).to(torch.int64)
        h = torch.index_select(src, 0, idx).unsqueeze(0)
        cos, sin = lm.rope(self.arangeB)
        ks, vs = [], []
        for layer in lm.layers:
            h, k, v = layer.prefill(h, cos, sin, self.causal)
            ks.append(k)
            vs.append(v)
        plen = rows + (Pn + self.Qn)
        last = torch.index_select(h[0], 0, (plen - 1).to(torch.int64))
        first = lm.head(last).to(torch.int32)
        kv = torch.stack([torch.cat(ks, 0), torch.cat(vs, 0)], 0)                               # [2, L, KV, B, D]
        if self.BMAX > B:
            kv = torch.cat([kv, torch.zeros(2, lm.L, lm.KV, self.BMAX - B, lm.D, dtype=DT)], dim=3)
        return first, plen.to(torch.int32), kv


class FastQ3LoopForCoreAI(nn.Module):
    """decode_q3: see the module docstring. `attn`: "metal" (the custom kernel) or "sdpa"
    (v2's concatenated-scores attention, for A/B). `nostop`: run exactly `max_new` steps
    (microbenchmarks only)."""

    def __init__(self, lm: FastQ3LM, bmax: int, max_new: int, eos: list[int], attn: str = "metal",
                 nostop: bool = False, gemv: str = "", rps: int = 4, fuse: bool = False, pv32: bool = False):
        super().__init__()
        self.lm, self.BMAX, self.N, self.eos = lm, bmax, max_new, list(eos)
        self.attn, self.nostop, self.gemv = attn, nostop, gemv
        self._nd = 0
        self.fuse = False
        if gemv:
            L0 = lm.layers[0]
            assert lm.layers[0].gate_up is not None
            d, inter = lm.hidden, L0.inter
            self._k_gu = self._kern(metal_qgemv(2 * inter, d, gemv, "norm", "none", rps, lm.eps))
            self._k_dn = self._kern(metal_qgemv(d, inter, gemv, "swiglu", "res", rps, lm.eps))
            self.fuse = fuse
            if fuse:
                H_, KV_, D_ = L0.H, L0.KV, L0.D
                self._k_qkv = self._kern(metal_qgemv((H_ + 2 * KV_) * D_, d, gemv, "norm", "none", rps, lm.eps))
                self._k_o = self._kern(metal_qgemv(d, H_ * D_, gemv, "none", "res", rps, lm.eps))
                self._af = [metal_gqa_fused(bmax, max_new, H_, KV_, D_, L0.scale, lm.eps, li) for li in range(lm.L)]
                self.register_buffer("af_grid", torch.tensor([1024 * H_, 1, 1], dtype=torch.uint32))
                self.register_buffer("af_tg", torch.tensor([1024, 1, 1], dtype=torch.uint32))
                self.register_buffer("af_o", torch.tensor([1, (H_ + 2 * KV_) * D_], dtype=torch.uint32))
                for li, layer in enumerate(lm.layers):
                    self.register_buffer(f"wq{li}", layer.wqk[0].clone())
                    self.register_buffer(f"wk{li}", layer.wqk[H_].clone())
            if fuse:
                V_ = lm.lm_head.out_features
                self._k_head = self._kern(metal_qgemv(V_, d, gemv, "norm", "argmax", rps, lm.eps))
                if gemv == "p32":
                    self.register_buffer("head_w", qparts(lm.lm_head)[0].contiguous().view(torch.int32).clone())
            for li, layer in enumerate(lm.layers):
                for nm in ("gate_up", "down") + (("qkv", "o") if fuse else ()):
                    w, sc = qparts(getattr(layer, nm))
                    if gemv == "p32":
                        w = w.contiguous().view(torch.int32).clone()
                        self.register_buffer(f"{nm}_w{li}", w)
        L0 = lm.layers[0]
        self.H, self.KV, self.D = L0.H, L0.KV, L0.D
        self.register_buffer("arangeB", torch.arange(bmax, dtype=torch.int32))
        self.register_buffer("arangeN", torch.arange(max_new, dtype=torch.int32))
        self.register_buffer("arangeW", torch.arange(REPEAT_WINDOW, dtype=torch.int32))
        self.register_buffer("ones_h", torch.ones(1, lm.hidden, dtype=DT))
        if attn == "metal":
            self._kerns = [metal_gqa_attn(bmax, max_new, self.H, self.KV, self.D, L0.scale, li, pv32="pv32" in _EXP or pv32)
                           for li in range(lm.L)]
            self.register_buffer("a_grid", torch.tensor([1024 * self.H, 1, 1], dtype=torch.uint32))
            self.register_buffer("a_tg", torch.tensor([1024, 1, 1], dtype=torch.uint32))
            self.register_buffer("a_shape", torch.tensor([1, self.H, 1, self.D], dtype=torch.uint32))

    def _kern(self, k):
        """(kernel, grid, threadgroup, result shape) with the dispatch tensors as module buffers."""
        i = self._nd
        self._nd += 1
        for nm, t in zip(("grid", "tg", "shape"), k._dispatch):
            self.register_buffer(f"disp{i}_{nm}", t.clone())
        return (k, i)

    def _call(self, kk, *args):
        k, i = kk
        return k.torch_custom_op(*args, getattr(self, f"disp{i}_grid"), getattr(self, f"disp{i}_tg"),
                                 getattr(self, f"disp{i}_shape"))

    def _w(self, layer, li, nm):
        w, sc = qparts(getattr(layer, nm))
        return (getattr(self, f"{nm}_w{li}") if self.gemv == "p32" else w), sc

    def _mlp(self, li, layer, h):
        if "nonorm2" in _EXP:
            g, u = layer.gate_up(h).split(layer.inter, dim=-1)
            return h + layer.down(F.silu(g) * u)
        if not self.gemv:
            return layer.mlp(h)
        w, sc = self._w(layer, li, "gate_up")
        gu = self._call(self._k_gu, h, w, sc, layer.w2)
        w, sc = self._w(layer, li, "down")
        return self._call(self._k_dn, gu, w, sc, h)

    def _step_layer(self, li, layer, h, cos, sin, kv, g, plen, ng, bias):
        H, KV, D = self.H, self.KV, self.D
        if self.fuse:
            if "oldqkv" in _EXP:
                qkv = layer.qkv(_rms(h, layer.w1, layer.eps))
            else:
                w, sc = self._w(layer, li, "qkv")
                qkv = self._call(self._k_qkv, h, w, sc, layer.w1)
            ok = self._af[li].torch_custom_op(qkv, getattr(self, f"wq{li}"), getattr(self, f"wk{li}"),
                                              cos.reshape(D), sin.reshape(D), kv, kv, g, g, plen, ng,
                                              self.af_grid, self.af_tg, self.af_o)
            o = ok[:, :H * D]
            kvn = ok[:, H * D:].reshape(2, KV, D)
            if "oldo" in _EXP:
                h = h + layer.o(o)
            else:
                w, sc = self._w(layer, li, "o")
                h = self._call(self._k_o, o, w, sc, h)
            return self._mlp(li, layer, h), kvn[0:1], kvn[1:2]
        q, k, v = layer._qkv(h.view(1, 1, -1), 1, cos, sin)                                   # [1,*,1,D]
        if self.attn == "metal":
            if "noattn" in _EXP:
                o = q
            else:
                o = self._kerns[li].torch_custom_op(q, kv, kv, g, g, k, v.contiguous(), plen, ng,
                                                    self.a_grid, self.a_tg, self.a_shape)
            h = h + layer.o(o.reshape(1, H * D))
            return (h if "nomlp" in _EXP else self._mlp(li, layer, h)), k, v
        return layer.step(h, cos, sin, kv[0, li:li + 1], kv[1, li:li + 1], g[0, li:li + 1], g[1, li:li + 1], bias)

    def forward(self, first, plen, kv):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, N, W, BM = lm.L, self.KV, self.D, self.N, REPEAT_WINDOW, self.BMAX
        arange_n, arange_w = self.arangeN, self.arangeW
        bias_p = torch.where(self.arangeB < plen, 0.0, -30000.0).to(DT).view(1, 1, 1, BM)

        lim = int(os.environ.get("Q3_STEPS", N))

        def cond(n, stop, seq, g):
            return ((n < lim) & (stop == 0)).any()

        def body(n, stop, seq, g):
            pos = plen + n - 1
            tok = torch.gather(seq, 0, (n - 1).to(torch.int64)).to(torch.int64)
            h = (tok.to(DT).view(1, 1) * self.ones_h) if "noembed" in _EXP else lm.embed(tok)
            cos, sin = lm.rope(pos)
            ng = (n - 1).to(torch.int32)
            bias = None
            if self.attn != "metal":
                bias = torch.cat([bias_p, torch.where(arange_n < n - 1, 0.0, -30000.0).to(DT).view(1, 1, 1, N)], -1)
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                if "nolayers" in _EXP:
                    if li == 0:
                        k0 = (h[:, :KV * D] * cos.reshape(1, D).repeat(1, KV)).view(1, KV, 1, D)
                    nks.append(k0)
                    nvs.append(k0)
                    continue
                h, k, v = self._step_layer(li, layer, h, cos, sin, kv, g, plen, ng, bias)
                nks.append(k)
                nvs.append(v)
            if "nohead" in _EXP:
                nxt = (h[:, :1] > 0).to(torch.int32).view(1)
            elif self.fuse and "oldhead" not in _EXP:
                w, sc = qparts(lm.lm_head)
                r = self._call(self._k_head, h, self.head_w if self.gemv == "p32" else w, sc, lm.wn)   # [NTG, 2]
                j = torch.argmax(r[:, 0], dim=0, keepdim=True)
                nxt = torch.index_select(r[:, 1], 0, j).to(torch.int32)
            else:
                nxt = lm.head(h).to(torch.int32)
            if self.fuse:                                                                          # [1, KV, D] each
                new = torch.stack([torch.cat(nks, 0), torch.cat(nvs, 0)], 0).unsqueeze(3)
            elif "nocat" in _EXP:
                new = nks[0].unsqueeze(0).expand(2, L, KV, 1, D)
            else:
                new = torch.stack([torch.cat(nks, 0), torch.cat(nvs, 0)], 0)                     # [2, L, KV, 1, D]
            idx = (n - 1).view(1, 1, 1, 1, 1).expand(2, L, KV, 1, D).to(torch.int64)
            g = g + new[:, :, :, :1, :1].sum() if "noscatter" in _EXP else g.scatter(3, idx, new)
            seq = torch.where(arange_n == n, nxt, seq)
            if self.nostop:
                return n + 1, stop.clone(), seq, g
            win = torch.gather(seq, 0, torch.clamp(arange_w + (n - W), min=0).to(torch.int64))
            rep = ((win[1:] == win[:-1]).all() | (win[2:] == win[:-2]).all() | (win[3:] == win[:-3]).all())
            rep = rep.view(1) & (n >= W)
            return n + 1, (_is_eos(nxt, self.eos) | rep).to(torch.int32), seq, g

        dev = first.device
        seq0 = torch.where(arange_n == 0, first, torch.zeros(N, dtype=torch.int32, device=dev))
        stop0 = torch.zeros(1, dtype=torch.int32, device=dev) if self.nostop else _is_eos(first, self.eos).to(torch.int32)
        init = (torch.ones(1, dtype=torch.int32, device=dev), stop0, seq0,
                torch.zeros(2, L, KV, N, D, dtype=DT, device=dev))
        n, _, seq, _ = while_loop(cond, body, init)
        return seq, n


def loop_example(m: FastQ3LoopForCoreAI):
    return (torch.zeros(1, dtype=torch.int32), torch.tensor([m.BMAX - 8], dtype=torch.int32),
            torch.zeros(2, m.lm.L, m.KV, m.BMAX, m.D, dtype=DT))


def prefill_example(m: FastQ3PrefillForCoreAI):
    return (torch.zeros(1, m.R, m.lm.hidden, dtype=DT), torch.tensor([m.R], dtype=torch.int32))


PREFILL_INPUTS, PREFILL_OUTPUTS = ["audio_embeds", "rows"], ["first", "plen", "kv"]
LOOP_INPUTS, LOOP_OUTPUTS = ["first", "plen", "kv"], ["seq", "n"]


# ---------------------------------------------------------------- two-level loop (v3 decode)
# A loop-carried tensor is copied whenever the loop body rewrites it (1.7 us per generated row per
# step on the 0.6B: 0.52 ms/step between N = 100 and N = 400). The decode therefore runs as an
# outer loop over blocks of BLK steps whose inner loop carries only a [2, L, KV, BLK, D] block;
# the outer loop writes the block into the [2, L, KV, N + BLK, D] generated cache once per block.

def _gqa3_src():
    def k4(t, l, r):
        return " + ".join(f"q{j} * float({t}[{_ix(l, 'LI', 'kh', r, f'lane + {32 * j}')}])" for j in range(4))

    def v4(t, l, r):
        return ", ".join(f"float({t}[{_ix(l, 'LI', 'kh', r, f'lane * 4 + {j}')}])" for j in range(4))

    own_k = " + ".join(f"q{j} * float(kn[{_ix('0', 'kh', '0', f'lane + {32 * j}')}])" for j in range(4))
    own_v = ", ".join(f"float(vn[{_ix('0', 'kh', '0', f'lane * 4 + {j}')}])" for j in range(4))
    qload = "\n".join(f"    const float q{j} = float(q[{_ix('0', 'h', '0', f'lane + {32 * j}')}]);" for j in range(4))
    return f"""
    const int h = int(tg.x);
    const int kh = h / GQ;
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    const int np = min(int(plen[{_ix('0')}]), BMAX);
    const int ng = min(int(ngen[{_ix('0')}]), NGEN);
    const int nb = min(int(nblk[{_ix('0')}]), NBLK);
    const int e1 = np + ng, e2 = np + ng + nb;
    const int tot = e2 + 1;
    threadgroup float p[BMAX + NGEN + NBLK + 1];
    threadgroup float red[32];
    threadgroup float4 part4[32 * 32];
{qload}
    float mloc = -INFINITY;
    for (int m = sg; m < tot; m += 32) {{
        float a;
        if (m < np) a = {k4('kp', '0', 'm')};
        else if (m < e1) a = {k4('kg', '0', 'm - np')};
        else if (m < e2) a = {k4('kb', '0', 'm - e1')};
        else a = {own_k};
        a = simd_sum(a) * SCALE;
        if (lane == 0) p[m] = a;
        mloc = max(mloc, a);
    }}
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
        else v = float4({own_v});
        a4 += p[m] * v;
    }}
    part4[sg * 32 + lane] = a4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {{
        float o_ = 0.0f;
        const int l4 = t >> 2, c = t & 3;
        for (int j = 0; j < 32; ++j) o_ += part4[j * 32 + l4][c];
        o[{_ix('0', 'h', '0', 't')}] = half(o_ / sm);
    }}
"""


def metal_gqa3(bmax: int, ngen: int, nblk: int, H: int, KV: int, D: int, scale: float, li: int):
    """Decode self-attention of layer `li` over [prompt rows < plen | generated rows < ngen |
    block rows < nblk | own row] read in place from kv [2, L, KV, BMAX, D], g [2, L, KV, NGEN, D],
    blk [2, L, KV, NBLK, D] and kn/vn [1, KV, 1, D] -> o [1, H, 1, D] f16."""
    assert D == 128
    key = ("gqa3", bmax, ngen, nblk, H, KV, li)
    if key in KERNELS:
        return KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    G = H // KV

    def ref(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, kg: torch.Tensor, vg: torch.Tensor,
            kb: torch.Tensor, vb: torch.Tensor, kn: torch.Tensor, vn: torch.Tensor,
            plen: torch.Tensor, ngen_: torch.Tensor, nblk_: torch.Tensor) -> torch.Tensor:
        dev = q.device
        valid = torch.cat([torch.arange(bmax, device=dev) < plen.reshape(1).to(dev),
                           torch.arange(ngen, device=dev) < ngen_.reshape(1).to(dev),
                           torch.arange(nblk, device=dev) < nblk_.reshape(1).to(dev),
                           torch.ones(1, dtype=torch.bool, device=dev)])
        K = torch.cat([kp[0, li], kg[0, li], kb[0, li], kn[0]], dim=1).float().repeat_interleave(G, 0)
        V = torch.cat([vp[1, li], vg[1, li], vb[1, li], vn[0]], dim=1).float().repeat_interleave(G, 0)
        s_ = (torch.matmul(q[0].float(), K.transpose(-1, -2)) * scale).masked_fill(~valid, float("-inf"))
        return torch.matmul(torch.softmax(s_, -1), V).unsqueeze(0).to(torch.float16)

    src = (_gqa3_src().replace("BMAX", str(bmax)).replace("NGEN", str(ngen)).replace("NBLK", str(nblk))
           .replace("GQ", str(G)).replace("SCALE", f"{scale:.9g}f").replace("LI", str(li)))
    k = TorchMetalKernel(
        name=f"qwen3_gqa3_b{bmax}_n{ngen}_k{nblk}_l{li}",
        input_names=["q", "kp", "vp", "kg", "vg", "kb", "vb", "kn", "vn", "plen", "ngen", "nblk"],
        result_names=["o"], src=src, torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    KERNELS[key] = k
    return k


class FastQ3Loop2ForCoreAI(nn.Module):
    """decode_q3 as a two-level loop (see above); same contract as FastQ3LoopForCoreAI:
    (first [1] i32, plen [1] i32, kv [2, L, KV, BMAX, D] f16) -> seq [N] i32, n [1] i32."""

    def __init__(self, lm: FastQ3LM, bmax: int, max_new: int, eos: list[int], blk: int = 16,
                 nostop: bool = False):
        super().__init__()
        assert max_new % blk == 0
        self.lm, self.BMAX, self.N, self.BLK, self.eos, self.nostop = lm, bmax, max_new, blk, list(eos), nostop
        L0 = lm.layers[0]
        self.H, self.KV, self.D = L0.H, L0.KV, L0.D
        self.NG = max_new + blk
        self.register_buffer("arangeN", torch.arange(max_new, dtype=torch.int32))
        self.register_buffer("arangeW", torch.arange(REPEAT_WINDOW, dtype=torch.int32))
        self.register_buffer("arangeK", torch.arange(blk, dtype=torch.int32))
        self._kerns = [metal_gqa3(bmax, self.NG, blk, self.H, self.KV, self.D, L0.scale, li) for li in range(lm.L)]
        self.register_buffer("a_grid", torch.tensor([1024 * self.H, 1, 1], dtype=torch.uint32))
        self.register_buffer("a_tg", torch.tensor([1024, 1, 1], dtype=torch.uint32))
        self.register_buffer("a_shape", torch.tensor([1, self.H, 1, self.D], dtype=torch.uint32))

    def forward(self, first, plen, kv):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, N, W, B, H = lm.L, self.KV, self.D, self.N, REPEAT_WINDOW, self.BLK, self.H
        arange_n, arange_w, arange_k = self.arangeN, self.arangeW, self.arangeK
        lim = int(os.environ.get("Q3_STEPS", N))

        def step(n, j, seq, g, blk):
            """Token seq[n + j - 1] at position plen + n + j - 1; its K/V become block row j."""
            m = n + j
            pos = plen + m - 1
            tok = torch.gather(seq, 0, (m - 1).to(torch.int64)).to(torch.int64)
            h = lm.embed(tok)
            cos, sin = lm.rope(pos)
            ng = (n - 1).to(torch.int32)
            nb = j.to(torch.int32)
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                q, k, v = layer._qkv(h.view(1, 1, -1), 1, cos, sin)
                o = self._kerns[li].torch_custom_op(q, kv, kv, g, g, blk, blk, k, v.contiguous(), plen, ng, nb,
                                                    self.a_grid, self.a_tg, self.a_shape)
                h = h + layer.o(o.reshape(1, H * D))
                h = layer.mlp(h)
                nks.append(k)
                nvs.append(v)
            nxt = lm.head(h).to(torch.int32)
            new = torch.stack([torch.cat(nks, 0), torch.cat(nvs, 0)], 0)                         # [2, L, KV, 1, D]
            idx = j.view(1, 1, 1, 1, 1).expand(2, L, KV, 1, D).to(torch.int64)
            blk = blk.scatter(3, idx, new)
            seq = torch.where(arange_n == m, nxt, seq)
            if self.nostop:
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
