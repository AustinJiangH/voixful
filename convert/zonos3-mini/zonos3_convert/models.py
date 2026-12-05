"""Export wrappers: the ZONOS3-Mini LM step / block prefill and the ZAC-1 keep2_plain decoder chunk.

Everything is derived from the upstream plain-PyTorch oracle (``zonos3.reference.lm.Zonos3LM``) and the codec's
stateful stream (``zonos3.codec.istft_head_a_20261002.stream.ISTFTStream``), rewritten for Core AI:

* no runtime-indexed weight selection and no data-dependent gathers: the embedding sum, speaker projection and
  condition rows are host lookups (the graphs take a pre-summed embedding row), RoPE cos/sin rows come from the host,
  the MoE runs all 64 experts and combines them with a [64] weight vector that is zero except at the top-2
  (dense-masked), codec codebook lookups are one-hot matmuls;
* all state is functional: GDN conv histories and recurrent states, the attention layers' new K/V rows and the codec's
  conv histories / KV windows are inputs and outputs; the host owns the buffers (no in-graph state writes);
* only 3-D/4-D tensors (grouped GQA as [kv_heads, rep*T, head_dim] batched matmuls).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CB, VOCAB, DIM = 10, 4098, 1024
GDN_H, GDN_D, GDN_K = 4, 128, 4
GDN_INNER = GDN_H * GDN_D            # 512
GDN_CH = 3 * GDN_INNER               # 1536 conv channels (q, k, v)
ATT_H, ATT_KV, ATT_D = 16, 4, 32
N_EXP, EXP_HID, LAT = 64, 1536, 256
MASK_NEG = -30000.0                  # additive mask value (finite: safe in fp16)
MAX_SEQ = 1536                       # attention cache rows: prompt + 1024 frames + EOS tail, with headroom


def rms(x, weight=None, eps=1e-5):
    xf = x.float()   # statistics in fp32 (an fp16 graph would overflow x^2)
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return y if weight is None else y * weight


def rope_tables(positions: torch.Tensor, theta: float = 10000.0, hd: int = ATT_D):
    """cos/sin [T, hd/2] of the LM's interleaved RoPE (float64 on the host, like the engine)."""
    freq = theta ** (-torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    ang = positions.to(torch.float64)[:, None] * freq[None, :]
    return ang.cos().float(), ang.sin().float()


def rope_interleaved(x, cos, sin):
    """x [T, H, D]; cos/sin [T, D/2] -> pairs (2i, 2i+1) rotated (zonos3.reference.lm.rope_interleaved)."""
    T, H, D = x.shape
    p = x.reshape(T, H, D // 2, 2)
    a, b = p[..., 0], p[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((a * c - b * s, a * s + b * c), -1).reshape(T, H, D)


class LMCore(nn.Module):
    """The LM's weights as plain fp32 buffers/params, laid out for the graphs."""

    def __init__(self, lm):
        super().__init__()
        c = lm.config
        assert (c.n_layers, c.dim, c.n_experts, c.moe_hidden, c.moe_routed_dim) == (11, DIM, N_EXP, EXP_HID, LAT)
        self.n_layers = c.n_layers
        self.gdn_layers = [l for l in range(c.n_layers) if c.uses_gdn(l)]
        self.att_layers = [l for l in range(c.n_layers) if not c.uses_gdn(l)]
        self.softcap = float(c.loss_softcap)
        self.eps = float(c.norm_eps)
        f32 = lambda t: nn.Parameter(t.detach().float().clone(), requires_grad=False)

        def lin(w):
            # matrices as nn.Linear so coreai_opt's palettizer / quantizer sees them as linear ops
            m = nn.Linear(w.shape[1], w.shape[0], bias=False)
            m.weight = f32(w)
            return m.requires_grad_(False)

        self.queries = f32(lm.block_attnres_queries)                        # [23, 1024]
        self.out_norm = f32(lm.out_norm.weight)
        self.head = lin(lm.multi_output.weight)                             # [40980, 1024]
        self.attn_norm = nn.ParameterList([f32(L.attention_norm.weight) for L in lm.layers])
        self.ffn_norm = nn.ParameterList([f32(L.ffn_norm.weight) for L in lm.layers])
        mods = nn.ModuleList()
        for li, L in enumerate(lm.layers):
            m = nn.Module()
            a = L.attention
            if c.uses_gdn(li):
                m.in_proj = lin(a.in_proj.weight)                           # [2056, 1024]
                m.conv = f32(a.conv.weight[:, 0, :])                        # [1536, 4]
                m.out_weight = f32(a.out_weight)                            # [128]
                m.neg_a = f32(-a.A_log.float().exp())                       # [4]
                m.dt_bias = f32(a.dt_bias)                                  # [4]
                m.wo = lin(a.wo.weight)                                     # [1024, 512]
            else:
                m.wq = lin(a.wq.weight)                                     # [512, 1024]
                m.wkv = lin(a.wkv.weight.reshape(2 * ATT_KV * ATT_D, DIM))  # [256, 1024]
                m.wo = lin(a.wo.weight)                                     # [1024, 512]
                m.temp = f32(a.temp.abs().reshape(1, ATT_H, 1))
                m.gater = lin(a.gater.weight)                               # [16, 1024]
            f = L.feed_forward
            if li == 0:
                m.w_in = lin(f.w_in.weight.reshape(-1, DIM))                # [4096, 1024]
                m.w_out = lin(f.w_out.weight)                               # [1024, 2048]
            else:
                m.router_norm = f32(f.router.rmsnorm_eda.weight)
                m.router = lin(f.router.router_linear.weight)               # [64, 1024]
                m.bias = f32(f.router.balancing_biases)                     # [64]
                m.latent_down = lin(f.latent_down.weight)                   # [256, 1024]
                m.latent_up = lin(f.latent_up.weight)                       # [1024, 256]
                # all experts' gate/up stacked: [64*3072, 256] (expert-major; gate rows then up rows)
                m.gate_up = lin(f.experts.gate_up_proj.reshape(N_EXP * 2 * EXP_HID, LAT))
                # all experts' down projections side by side: [256, 64*1536]
                m.down = lin(f.experts.down_proj.permute(1, 0, 2).reshape(LAT, N_EXP * EXP_HID))
            mods.append(m)
        self.L = mods

    # -- pieces ---------------------------------------------------------------------------------------------------

    def route(self, sources, q):
        bank = torch.stack(sources)                                         # [n, T, D]
        keys = rms(bank, eps=self.eps)
        w = torch.softmax((keys * q).sum(-1), dim=0)                        # [n, T]
        return (bank * w.unsqueeze(-1)).sum(0)

    def gdn(self, li, x, conv_hist, state):
        """x [T, D]; conv_hist [1536, 3]; state [4, 128(v), 128(k)] -> out, hist', state'."""
        m = self.L[li]
        T = x.shape[0]
        proj = m.in_proj(x)
        qkv, z, aa, b = proj.split((GDN_CH, GDN_INNER, GDN_H, GDN_H), -1)
        seq = torch.cat((conv_hist, qkv.t()), -1)                           # [1536, T+3]
        w = m.conv
        conv = sum(w[:, k:k + 1] * seq[:, k:k + T] for k in range(GDN_K))  # depthwise causal, weight[0] oldest
        conv = F.silu(conv).t()                                             # [T, 1536]
        hist = seq[:, T:T + GDN_K - 1]
        # the delta-rule recurrence (and its inputs) in fp32 whatever the graph dtype: the state is carried for
        # ~1000 steps (upstream accumulates it in fp32 too)
        q, k, v = [p.reshape(T, GDN_H, GDN_D).float() for p in conv.split(GDN_INNER, -1)]
        aa, b = aa.float(), b.float()
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (GDN_D ** -0.5)
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
        decay = torch.exp(m.neg_a * F.softplus(aa + m.dt_bias))            # [T, 4]
        beta = torch.sigmoid(b)                                             # [T, 4]
        outs = []
        for t in range(T):
            state = state * decay[t].reshape(GDN_H, 1, 1)
            kt = k[t].reshape(GDN_H, GDN_D, 1)
            pred = torch.matmul(state, kt)                                  # [4, 128, 1]
            delta = beta[t].reshape(GDN_H, 1, 1) * (v[t].reshape(GDN_H, GDN_D, 1) - pred)
            state = state + torch.matmul(delta, kt.transpose(1, 2))
            outs.append(torch.matmul(state, q[t].reshape(GDN_H, GDN_D, 1)).reshape(1, GDN_H, GDN_D))
        rec = torch.cat(outs, 0).to(x.dtype)                                # [T, 4, 128]
        normed = rms(rec, m.out_weight, eps=1e-5)
        gated = (normed * F.silu(z.reshape(T, GDN_H, GDN_D))).reshape(T, GDN_INNER)
        return m.wo(gated), hist, state

    def attention(self, li, x, cos, sin, k_cache, v_cache, cache_mask, causal):
        """x [T, D]; k/v_cache [S, 4, 32] (roped K); cache_mask [1, 1, S]; causal [1, 4T, T] -> out, k_new, v_new."""
        m = self.L[li]
        T = x.shape[0]
        gate = torch.sigmoid(m.gater(x))                               # [T, 16]
        q = m.wq(x).reshape(T, ATT_H, ATT_D)
        kv = m.wkv(x)
        k = kv[:, :ATT_KV * ATT_D].reshape(T, ATT_KV, ATT_D)
        v = kv[:, ATT_KV * ATT_D:].reshape(T, ATT_KV, ATT_D)
        q = rms(q, eps=1e-6) * m.temp
        k = rms(k, eps=1e-6)
        q = rope_interleaved(q, cos, sin)
        k = rope_interleaved(k, cos, sin)
        rep = ATT_H // ATT_KV
        qg = q.reshape(T, ATT_KV, rep, ATT_D).permute(1, 2, 0, 3).reshape(ATT_KV, rep * T, ATT_D)
        kc, vc = k_cache.permute(1, 0, 2), v_cache.permute(1, 0, 2)        # [4, S, 32]
        kn, vn = k.permute(1, 0, 2), v.permute(1, 0, 2)                    # [4, T, 32]
        scale = ATT_D ** -0.5
        sc = torch.matmul(qg, kc.transpose(1, 2)) * scale + cache_mask      # [4, 4T, S]
        sn = torch.matmul(qg, kn.transpose(1, 2)) * scale + causal          # [4, 4T, T]
        p = torch.softmax(torch.cat((sc, sn), -1), -1)
        S = kc.shape[1]
        o = torch.matmul(p[..., :S], vc) + torch.matmul(p[..., S:], vn)     # [4, 4T, 32]
        o = o.reshape(ATT_KV, rep, T, ATT_D).permute(2, 0, 1, 3).reshape(T, ATT_H, ATT_D)
        o = (o * gate.unsqueeze(-1)).reshape(T, ATT_H * ATT_D)
        return m.wo(o), k, v

    def ffn(self, li, x):
        m = self.L[li]
        if li == 0:
            flat = m.w_in(x)
            return m.w_out(flat[:, :2048] * F.silu(flat[:, 2048:]))
        T = x.shape[0]
        # the router (norm, matmul, top-2 selection, combine weights) runs in fp32 whatever the graph dtype: upstream
        # keeps balancing_biases fp32 and selects on logits.float() - bias (reference/lm.py Zonos3LM.cast and
        # _feed_forward); convert.py keeps router_norm / router / bias fp32 in the fp16 graph
        logits = m.router(rms(x.float(), m.router_norm, eps=self.eps))  # [T, 64] fp32
        sel = logits - m.bias
        m1 = sel.max(-1, keepdim=True).values
        m2 = torch.where(sel >= m1, torch.full_like(sel, MASK_NEG), sel).max(-1, keepdim=True).values
        chosen = sel >= m2                                                  # the top-2 (ties: measure zero)
        w = torch.softmax(torch.where(chosen, logits, torch.full_like(logits, MASK_NEG)), -1).to(x.dtype)  # [T, 64]
        latent = m.latent_down(x)                                      # [T, 256]
        gu = m.gate_up(latent).reshape(T, N_EXP, 2, EXP_HID)
        h = F.silu(gu[:, :, 0]) * gu[:, :, 1] * w.unsqueeze(-1)            # [T, 64, 1536]
        return m.latent_up(m.down(h.reshape(T, N_EXP * EXP_HID)))

    def forward_rows(self, emb, cos, sin, conv_in, gdn_in, k_cache, v_cache, cache_mask, causal):
        """emb [T, D] pre-summed (row-replaced) embedding; returns logits of the LAST row and the new state."""
        x = rms(emb, eps=self.eps)
        sources = [x]
        convs, states, ks, vs = [], [], [], []
        gi = ai = 0
        for li in range(self.n_layers):
            h = rms(self.route(sources, self.queries[2 * li]), self.attn_norm[li], self.eps)
            if li in self.gdn_layers:
                out, hist, st = self.gdn(li, h, conv_in[gi], gdn_in[gi])
                convs.append(hist.unsqueeze(0))
                states.append(st.unsqueeze(0))
                gi += 1
            else:
                out, k, v = self.attention(li, h, cos, sin, k_cache[ai], v_cache[ai], cache_mask, causal)
                ks.append(k.unsqueeze(0))
                vs.append(v.unsqueeze(0))
                ai += 1
            sources.append(out)
            h = rms(self.route(sources, self.queries[2 * li + 1]), self.ffn_norm[li], self.eps)
            sources.append(self.ffn(li, h))
        last = self.route(sources, self.queries[-1])[-1:]
        logits = self.head(rms(last, self.out_norm, self.eps)).reshape(N_CB, VOCAB)
        logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits, torch.cat(convs, 0), torch.cat(states, 0), torch.cat(ks, 0), torch.cat(vs, 0)


class Zonos3RowsForCoreAI(nn.Module):
    """``step_zonos3`` (T = 1) and ``prefill_zonos3_<T>``: T rows continuing the host-owned state.

    inputs:  emb [T, 1024] f32 (summed / replaced embedding rows), rope_cos/rope_sin [T, 16] (positions pos0..pos0+T-1),
             cache_mask [1, MAX_SEQ] (0 for cached rows < pos0, else MASK_NEG),
             conv_state [9, 1536, 3], gdn_state [9, 4, 128, 128], k_cache/v_cache [2, MAX_SEQ, 4, 32]
    outputs: logits [10, 4098] (last row, softcapped), conv_state_out, gdn_state_out, k_new/v_new [2, T, 4, 32]
    """

    def __init__(self, lm_or_core, T: int):
        super().__init__()
        self.core = lm_or_core if isinstance(lm_or_core, LMCore) else LMCore(lm_or_core)
        self.T = T
        rep = ATT_H // ATT_KV
        tri = torch.triu(torch.full((T, T), MASK_NEG), diagonal=1)          # [T(q), T(k)]
        self.register_buffer("causal", tri.repeat(rep, 1).unsqueeze(0))     # rows (r, t) -> [1, 4T, T]

    def forward(self, emb, rope_cos, rope_sin, cache_mask, conv_state, gdn_state, k_cache, v_cache):
        mask = cache_mask.reshape(1, 1, -1)
        logits, conv, st, k, v = self.core.forward_rows(
            emb, rope_cos, rope_sin, conv_state, gdn_state, k_cache, v_cache, mask, self.causal.to(emb.dtype))
        return logits, conv, st, k, v


# ================================================================================================= codec decoder


def _wn_weight(conv) -> torch.Tensor:
    """The effective weight of a (possibly weight-normed) Conv1d."""
    if hasattr(conv, "parametrizations") and "weight" in conv.parametrizations:
        return conv.weight.detach()
    if hasattr(conv, "weight_g"):
        g, v = conv.weight_g.detach(), conv.weight_v.detach()
        return g * v / v.norm(dim=(1, 2), keepdim=True)
    return conv.weight.detach()


def _rope_table(positions: torch.Tensor, hd: int):
    freq = torch.exp(torch.arange(hd // 2, dtype=torch.float64) * (-math.log(10000.0) * 2 / hd))
    ang = positions.to(torch.float64)[:, None] * freq[None, :]
    return ang.cos().float(), ang.sin().float()


def _rope_pairs(z, cos, sin):
    """z [H, T, D]; adjacent (real, imag) pairs (zonos3 MossLayer); cos/sin [T, D/2]."""
    H, T, D = z.shape
    p = z.reshape(H, T, D // 2, 2)
    r, i = p[..., 0], p[..., 1]
    return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).reshape(H, T, D)


class ZacChunkForCoreAI(nn.Module):
    """``decode_zac_<n>``: n undelayed code frames continuing the stream -> the iSTFT head's two branch outputs.

    The host owns the stream state and runs the overlap-add iSTFT + FIR mixer + 44160->44100 resampler
    (``zonos3.codec.stream_host``), exactly as the ggml / web servers do.

    KV windows hold the last ``context-1`` rows of UN-rotated K and V per transformer layer; each call rotates the
    window and the new rows by positions relative to the chunk start (RoPE scores depend only on relative position),
    so no absolute position enters the graph -- only ``frames`` (code frames decoded so far) to mask window rows from
    before the stream start.

    inputs:  codes [n, 10] i32 (a residual code of -1 = missing: left out of the RVQ sum), frames [1] i32,
             sem_hist [4, 768, 6], head_hist [8, 768, 6], kv_<s> [2*layers (k, v), heads, W_s, 64] per stage
    outputs: y0 [16n, 738], y1 [16n, 2210] (log-magnitude | phase per n_fft branch), the states after
    """

    def __init__(self, codec, n: int):
        super().__init__()
        from zonos3.codec.hybrid10_dual_encoding.base_model import MossStage, Patch

        self.n = n
        q = codec.quantizer
        sem_vq = q.semantic_quantizer.quantizers[0]
        f32 = lambda t: nn.Parameter(t.detach().float().clone(), requires_grad=False)
        self.sem_cb = f32(sem_vq.codebook.weight)                                   # [4096, 8]
        self.sem_out_w = f32(_wn_weight(sem_vq.out_proj)[:, :, 0])                  # [768, 8]
        self.sem_out_b = f32(sem_vq.out_proj.bias)
        self.res_cb = f32(torch.stack([vq.codebook.weight for vq in q.quantizer.quantizers]))       # [9, 4096, 8]
        self.res_w = f32(torch.stack([_wn_weight(vq.out_proj)[:, :, 0] for vq in q.quantizer.quantizers]))  # [9,1024,8]
        self.res_b = f32(torch.stack([vq.out_proj.bias for vq in q.quantizer.quantizers]))          # [9, 1024]
        blocks = list(codec.semantic_head)
        self.sem_blocks = nn.ModuleList(blocks[:-1])
        self.sem_proj_w = f32(_wn_weight(blocks[-1])[:, :, 0])                      # [1024, 768]
        self.sem_proj_b = f32(blocks[-1].bias)
        self.head = codec.head
        self.register_buffer("arange_cb", torch.arange(4096, dtype=torch.int32))
        # stages: (kind, module, codes-per-frame factor)
        self.plan = []
        cpf = 1
        self.stages = nn.ModuleList()
        self.windows = []
        for st in codec.stages:
            if isinstance(st, Patch):
                self.plan.append(("patch", st.size))
                cpf *= st.size
            elif isinstance(st, MossStage):
                ctx = st.layers[0].context
                assert all(l.context == ctx for l in st.layers)
                W = ctx - 1
                si = len(self.stages)
                self.stages.append(st)
                self.windows.append((W, ctx, cpf, st.layers[0].heads, st.layers[0].head_dim, len(st.layers)))
                t = n * cpf
                # relative positions: window rows -W..-1, new rows 0..t-1
                kc, ks = _rope_table(torch.arange(-W, t), st.layers[0].head_dim)
                qc, qs = _rope_table(torch.arange(0, t), st.layers[0].head_dim)
                self.register_buffer(f"kcos{si}", kc)
                self.register_buffer(f"ksin{si}", ks)
                self.register_buffer(f"qcos{si}", qc)
                self.register_buffer(f"qsin{si}", qs)
                # static window part of the mask: query i sees key p iff 0 <= i - p < ctx
                qi = torch.arange(t)[:, None]
                kp = torch.arange(-W, t)[None, :]
                delta = qi - kp
                static = torch.where((delta >= 0) & (delta < ctx), 0.0, MASK_NEG)
                self.register_buffer(f"smask{si}", static.unsqueeze(0))            # [1, t, W+t]
                self.register_buffer(f"kpos{si}", torch.arange(-W, 0, dtype=torch.int32))  # window rel positions
                self.plan.append(("moss", si))
            else:
                raise ValueError(type(st))
        assert cpf == 16

    def _convnext(self, block, x, hist):
        """SemanticConvNeXt with the left zero padding replaced by the stream's history. x [768, t], hist [768, 6]."""
        xf = torch.cat((hist, x), -1)                                               # [768, t+6]
        t = x.shape[-1]
        w = block.dwconv.weight[:, 0, :]                                            # [768, 7]
        h = sum(w[:, k:k + 1] * xf[:, k:k + t] for k in range(7)) + block.dwconv.bias.unsqueeze(-1)
        h = h.t()                                                                   # [t, 768]
        h = block.pwconv2(F.gelu(block.pwconv1(block.norm(h))))
        return x + h.t(), xf[:, -6:]

    def _moss(self, si, x, kv, frames):
        """x [t, d_in] -> [t, d_out]; kv [2*layers (k, v interleaved), H, W, hd] -> kv'."""
        st = self.stages[si]
        W, ctx, cpf, H, hd, nl = self.windows[si]
        t = x.shape[0]
        kcos, ksin = getattr(self, f"kcos{si}"), getattr(self, f"ksin{si}")
        qcos, qsin = getattr(self, f"qcos{si}"), getattr(self, f"qsin{si}")
        # window rows from before the stream start (absolute position < 0) are masked
        valid = (getattr(self, f"kpos{si}") + frames * cpf) >= 0                      # [W]
        vmask = torch.where(valid, 0.0, MASK_NEG)
        vmask = torch.cat((vmask, torch.zeros(t, dtype=vmask.dtype)), 0).reshape(1, 1, W + t)
        mask = getattr(self, f"smask{si}") + vmask                                   # [1, t, W+t]
        x = st.input_proj(x)
        new_kv = []
        for li, layer in enumerate(st.layers):
            d = layer.qkv.weight.shape[1]
            qkv = layer.qkv(layer.norm1(x)).reshape(t, 3, H, hd)
            q = qkv[:, 0].permute(1, 0, 2)                                           # [H, t, hd]
            k = qkv[:, 1].permute(1, 0, 2)
            v = qkv[:, 2].permute(1, 0, 2)
            kw = torch.cat((kv[2 * li], k), 1)                                       # [H, W+t, hd] un-rotated
            vw = torch.cat((kv[2 * li + 1], v), 1)
            qr = _rope_pairs(q, qcos, qsin)
            kr = _rope_pairs(kw, kcos, ksin)
            s = torch.matmul(qr, kr.transpose(1, 2)) * (hd ** -0.5) + mask           # [H, t, W+t]
            a = torch.matmul(torch.softmax(s, -1), vw)                               # [H, t, hd]
            a = a.permute(1, 0, 2).reshape(t, d)
            x = x + layer.attention_scale * layer.attention_out(a)
            x = x + layer.ffn_scale * layer.ffn(layer.norm2(x))
            new_kv += [kw[:, t:].unsqueeze(0), vw[:, t:].unsqueeze(0)]               # last W rows
        out = x if isinstance(st.output_proj, nn.Identity) else st.output_proj(x)
        return out, torch.cat(new_kv, 0)

    def forward(self, codes, frames, sem_hist, head_hist, kv0, kv1, kv2, kv3, kv4):
        n = self.n
        c = codes.to(torch.int32)
        onehot = lambda col: (c[:, col:col + 1] == self.arange_cb.reshape(1, 4096)).to(torch.float32)  # [n, 4096]
        sem = (onehot(0) @ self.sem_cb) @ self.sem_out_w.t() + self.sem_out_b       # [n, 768]
        x = sem.t()                                                                 # [768, n]
        new_sem = []
        for i, block in enumerate(self.sem_blocks):
            x, h = self._convnext(block, x, sem_hist[i])
            new_sem.append(h.unsqueeze(0))
        z = (x.t() @ self.sem_proj_w.t() + self.sem_proj_b)                          # [n, 1024]
        for i in range(9):
            col = 1 + i
            part = (onehot(col) @ self.res_cb[i]) @ self.res_w[i].t() + self.res_b[i]
            present = (c[:, col:col + 1] >= 0).to(torch.float32)
            z = z + part * present
        x = z.t().unsqueeze(0)                                                      # [1, 1024, n]
        kvs = [kv0, kv1, kv2, kv3, kv4]
        new_kv = [None] * 5
        for kind, arg in self.plan:
            if kind == "patch":
                b, ch, t = x.shape
                h = arg
                x = x.reshape(b, ch // h, h, t).permute(0, 1, 3, 2).reshape(b, ch // h, t * h)
            else:
                y, new_kv[arg] = self._moss(arg, x[0].t(), kvs[arg], frames)
                x = y.t().unsqueeze(0)
        h = x[0]                                                                    # [768, 16n]
        new_head = []
        for i, block in enumerate(self.head.blocks):
            h, hh = self._convnext(block, h, head_hist[i])
            new_head.append(hh.unsqueeze(0))
        hn = self.head.norm(h.t())                                                  # [16n, 768]
        y0 = self.head.outs[0](hn)
        y1 = self.head.outs[1](hn)
        return (y0, y1, torch.cat(new_sem, 0), torch.cat(new_head, 0), *new_kv)

    def zero_state(self):
        sem = torch.zeros(len(self.sem_blocks), 768, 6)
        head = torch.zeros(len(self.head.blocks), 768, 6)
        kvs = [torch.zeros(2 * nl, H, W, hd) for (W, ctx, cpf, H, hd, nl) in self.windows]
        return sem, head, kvs
