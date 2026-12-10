"""Granite Speech 5.0 v2 graphs (`--graph v2`): the encoder recipe on the audio
side and the whole greedy decode as ONE in-graph while loop on the LLM side.

  encode_<F> : (audio [1, F*320] f32, length [1] i32) -> audio_embeds [1, R, 2048] f16
               same contract as models.Granite5EncoderForCoreAI (R = ceil(F/15)*3).
  decode_g5_<F> : (audio_embeds [1, R, 2048] f16, rows [1] i32) -> seq [N] i32, n [1] i32
               the prompt [pre ids ; first `rows` audio rows ; post ids] is spliced
               in-graph, prefilled in one parallel pass, then greedily decoded by a
               torch `while_loop` (-> `coreai.while_`) until <|end_of_text|>, N tokens,
               or a sustained period-1..3 repetition over the last 32 tokens (the
               engine's guard). seq[:n] are the chosen tokens, the first one coming
               from the prefill.

Encoder (16-layer conformer, Shaw relative positions, 200-frame blocks) as in the
Granite NAR v2 encoder (convert/granite-speech/granite_convert/fast.py), plus the
padding masks of models.py: fp16 activations (mel front-end and the mid-layer CTC
softmax stay fp32); q and kv fused; block attention as one SDPA with the Shaw
term + key padding mask as the additive float mask; 1x1 convs as Linears, BN
folded into the depthwise conv, the 0.5 FFN factor folded into down_proj; the
Q-Former projector in fp16 with SDPA.

LLM (40-layer Granite, GQA 16/4, YaRN RoPE): fp16 activations; q/k/v and gate/up
fused; residual_multiplier folded into o_proj / down_proj; RMSNorm with fp32
accumulation; in the loop each step attends with the 4 query heads of a KV group
laid out as 4 query rows ([1, KV, 4, D] against [1, KV, M, D]), so the GQA step is
a plain SDPA; RoPE for the loop position is computed in-graph (cos/sin of
pos * inv_freq, times the YaRN attention scaling). The self-attention cache
[L, KV, M, D] f16 is a loop-carried value (M = R + |pre| + |post| + N).
Weights: int8 with one scale per 32 input channels on every Linear (coreai-opt
cannot trace while_loop, so the Linears are quantized on a one-step probe module
that shares them, then the loop module uses the probe's quantized copies).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .models import BLOCK, HOP, Granite5MelFrontEnd

DT = torch.float16
NEG = -30000.0
REPEAT_WINDOW = 32


def _cat_linear(linears: list[nn.Linear], scale: float = 1.0) -> nn.Linear:
    w = torch.cat([l.weight.detach() for l in linears], 0) * scale
    bias = any(l.bias is not None for l in linears)
    out = nn.Linear(w.shape[1], w.shape[0], bias=bias)
    out.weight.data.copy_(w)
    if bias:
        out.bias.data.copy_(torch.cat([
            l.bias.detach() if l.bias is not None else torch.zeros(l.weight.shape[0]) for l in linears]) * scale)
    return out


def _conv1x1_linear(conv: nn.Conv1d) -> nn.Linear:
    out = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
    out.weight.data.copy_(conv.weight.detach()[:, :, 0])
    if conv.bias is not None:
        out.bias.data.copy_(conv.bias.detach())
    return out


# ---------------------------------------------------------------- encoder


class _FF(nn.Module):
    def __init__(self, ff: nn.Module):
        super().__init__()
        self.ln = ff.pre_norm
        self.up = ff.up_proj
        self.down = _cat_linear([ff.down_proj], 0.5)     # the block's 0.5 * ff(x)

    def forward(self, h):
        return self.down(F.silu(self.up(self.ln(h))))


class _Attn(nn.Module):
    def __init__(self, a: nn.Module, attention_dists: torch.Tensor):
        super().__init__()
        self.ln = a.pre_norm
        self.H, self.D, self.C = a.num_heads, a.dim_head, a.context_size
        self.scale = a.scale
        self.qkv = _cat_linear([a.to_q, a.to_kv])         # [q | k | v]
        self.o = a.to_out
        rel = a.rel_pos_emb.weight.detach()[attention_dists] * self.scale     # [C, C, D]
        self.register_buffer("rel_t", rel.transpose(1, 2).contiguous())     # [C, D, C]

    def forward(self, h, key_add):
        T = h.shape[1]
        H, D, C = self.H, self.D, self.C
        nb = T // C
        x = self.qkv(self.ln(h)).view(nb, C, 3 * H, D).transpose(1, 2)        # [nb, 3H, C, D]
        q, k, v = x[:, :H], x[:, H:2 * H], x[:, 2 * H:]
        bias = torch.matmul(q.permute(2, 0, 1, 3).reshape(C, nb * H, D), self.rel_t.to(q.dtype))
        bias = bias.view(C, nb, H, C).permute(1, 2, 0, 3) + key_add          # [nb, H, C(q), C(k)]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.scale)
        return self.o(o.transpose(1, 2).reshape(1, T, H * D))


class _Conv(nn.Module):
    def __init__(self, c: nn.Module):
        super().__init__()
        self.ln = c.norm
        self.up = _conv1x1_linear(c.up_conv)
        self.down = _conv1x1_linear(c.down_conv)
        dw, bn = c.depth_conv.conv, c.batch_norm
        self.pad = c.depth_conv.padding
        s = bn.weight.detach().double() / torch.sqrt(bn.running_var.detach().double() + bn.eps)
        self.dw = nn.Conv1d(dw.in_channels, dw.out_channels, dw.kernel_size[0], groups=dw.groups, bias=True)
        self.dw.weight.data.copy_((dw.weight.detach().double() * s.view(-1, 1, 1)).float())
        self.dw.bias.data.copy_((bn.bias.detach().double() - bn.running_mean.detach().double() * s).float())

    def forward(self, h, frame_mul):
        x = self.up(self.ln(h))
        a, g = x.chunk(2, dim=-1)
        x = (a * torch.sigmoid(g) * frame_mul).transpose(1, 2)               # zero past the real length
        x = F.silu(self.dw(F.pad(x, self.pad)))
        return self.down(x.transpose(1, 2))


class _Block(nn.Module):
    def __init__(self, blk: nn.Module, attention_dists: torch.Tensor):
        super().__init__()
        self.ff1 = _FF(blk.ff1)
        self.attn = _Attn(blk.attn, attention_dists)
        self.conv = _Conv(blk.conv)
        self.ff2 = _FF(blk.ff2)
        self.post_norm = blk.post_norm

    def forward(self, h, frame_mul, key_add):
        h = h + self.ff1(h)
        h = h + self.attn(h, key_add)
        h = h + self.conv(h, frame_mul)
        h = h + self.ff2(h)
        return self.post_norm(h)


class _QFormerAttn(nn.Module):
    """BLIP-2 Q-Former attention block (self or cross) with SDPA."""

    def __init__(self, block: nn.Module):
        super().__init__()
        a = block.attention
        self.H, self.D = a.num_attention_heads, a.attention_head_size
        self.q, self.k, self.v = a.query, a.key, a.value
        self.output = block.output

    def forward(self, x, kv):
        P, Tq, _ = x.shape
        Tk = kv.shape[1]
        H, D = self.H, self.D
        q = self.q(x).view(P, Tq, H, D).transpose(1, 2)
        k = self.k(kv).view(P, Tk, H, D).transpose(1, 2)
        v = self.v(kv).view(P, Tk, H, D).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, scale=D ** -0.5).transpose(1, 2).reshape(P, Tq, H * D)
        return self.output(o, x)


class FastG5Encoder(nn.Module):
    """Window-independent: (feats [1, F, 160] f32, n_enc [1, 1] i32) -> audio_embeds [1, ceil(F/15)*3, 2048]."""

    def __init__(self, model: nn.Module):
        super().__init__()
        inner = model.model if hasattr(model, "model") else model
        enc = inner.encoder
        cfg = enc.config
        seq = torch.arange(cfg.context_size)
        dists = torch.clamp(seq.view(-1, 1) - seq.view(1, -1), -cfg.context_size, cfg.context_size) + cfg.max_pos_emb
        self.input_linear = enc.input_linear
        self.layers = nn.ModuleList([_Block(b, dists) for b in enc.layers])
        self.out, self.out_mid = enc.out, enc.out_mid
        self.mid = cfg.num_layers // 2
        pj = inner.projector
        self.win, self.nq = pj.window_size, pj.num_queries
        qf = pj.qformer
        self.q_ln = qf.layernorm
        self.query = nn.Parameter(pj.query.detach().clone(), requires_grad=False)
        self.q_self = nn.ModuleList([_QFormerAttn(l.attention) for l in qf.encoder.layer])
        self.q_cross = nn.ModuleList([_QFormerAttn(l.crossattention) for l in qf.encoder.layer])
        self.q_inter = nn.ModuleList([l.intermediate_query for l in qf.encoder.layer])
        self.q_out = nn.ModuleList([l.output_query for l in qf.encoder.layer])
        self.linear = pj.linear
        self.dt = DT

    def forward(self, feats, n_enc):
        T = feats.shape[1]
        nb = T // BLOCK
        ok = (torch.arange(T, dtype=torch.int32, device=feats.device).view(1, T) < n_enc).to(self.dt)          # [1, T]
        frame_mul = ok.view(1, T, 1)
        key_add = ((1 - ok) * NEG).view(nb, 1, 1, BLOCK)
        h = self.input_linear(feats.to(self.dt))
        for i, layer in enumerate(self.layers, start=1):
            h = layer(h, frame_mul, key_add)
            if i == self.mid:
                p = torch.softmax(self.out(h).float(), dim=-1).to(self.dt)
                h = h + self.out_mid(p)
        h = h * frame_mul
        P = math.ceil(T / self.win)
        if P * self.win != T:
            h = F.pad(h, (0, 0, 0, P * self.win - T))
        enc = h.view(P, self.win, h.shape[-1])
        q = self.q_ln(self.query.to(self.dt)).expand(P, self.nq, -1)
        for li in range(len(self.q_self)):
            q = self.q_self[li](q, q)
            q = self.q_cross[li](q, enc)
            q = self.q_out[li](self.q_inter[li](q), q)
        return self.linear(q.reshape(1, P * self.nq, q.shape[-1]))


class FastG5EncodeForCoreAI(nn.Module):
    """encode_<F>: (audio [1, F*320] f32, length [1] i32) -> audio_embeds [1, R, 2048] f16."""

    def __init__(self, encoder: FastG5Encoder, frames: int):
        super().__init__()
        assert frames % BLOCK == 0
        self.frames = frames
        self.mel = Granite5MelFrontEnd(frames)
        self.encoder = encoder

    def forward(self, audio, length):
        n_enc = torch.div(torch.div(length, HOP, rounding_mode="floor") + 1, 2, rounding_mode="floor")
        return self.encoder(self.mel(audio), n_enc.view(1, 1))


# ---------------------------------------------------------------- LLM


def _rms(x, w, eps):
    v = x.float()
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    return (v * w).to(x.dtype)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin


class _G5Layer(nn.Module):
    def __init__(self, layer: nn.Module, residual_multiplier: float):
        super().__init__()
        a, m = layer.self_attn, layer.mlp
        self.D = a.head_dim
        self.H = a.q_proj.out_features // self.D
        self.KV = a.k_proj.out_features // self.D
        self.scale = float(a.scaling)
        self.eps = layer.input_layernorm.variance_epsilon
        self.register_buffer("w1", layer.input_layernorm.weight.detach().float().clone())
        self.register_buffer("w2", layer.post_attention_layernorm.weight.detach().float().clone())
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.o = _cat_linear([a.o_proj], residual_multiplier)
        self.gate_up = _cat_linear([m.gate_proj, m.up_proj])
        self.down = _cat_linear([m.down_proj], residual_multiplier)
        self.inter = m.gate_proj.out_features

    def mlp(self, h):
        g, u = self.gate_up(_rms(h, self.w2, self.eps)).split(self.inter, dim=-1)
        return h + self.down(F.silu(g) * u)

    def prefill(self, h, cos, sin, mask):
        """h [1, T, d]; cos/sin [1, 1, T, D]; mask [1, 1, T, T] bool -> (h, k, v [1, KV, T, D])."""
        T = h.shape[1]
        H, KV, D = self.H, self.KV, self.D
        x = self.qkv(_rms(h, self.w1, self.eps)).view(1, T, H + 2 * KV, D).transpose(1, 2)
        q = _rope(x[:, :H], cos, sin)
        k = _rope(x[:, H:H + KV], cos, sin)
        v = x[:, H + KV:]
        G = H // KV
        kr = k.unsqueeze(2).expand(1, KV, G, T, D).reshape(1, H, T, D)
        vr = v.unsqueeze(2).expand(1, KV, G, T, D).reshape(1, H, T, D)
        o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask, scale=self.scale)
        h = h + self.o(o.transpose(1, 2).reshape(1, T, H * D))
        return self.mlp(h), k, v

    def step(self, h, cos, sin, kc, vc, mask):
        """One token. h [1, d]; cos/sin [1, 1, 1, D]; kc/vc [1, KV, M, D] (rows < pos);
        mask [1, 1, 1, M+1] bool -> (h, k, v [1, KV, 1, D])."""
        H, KV, D = self.H, self.KV, self.D
        G = H // KV
        x = self.qkv(_rms(h, self.w1, self.eps)).view(1, H + 2 * KV, 1, D)
        q = _rope(x[:, :H], cos, sin).view(1, KV, G, D)           # a group's query heads as rows
        k = _rope(x[:, H:H + KV], cos, sin)
        v = x[:, H + KV:]
        o = F.scaled_dot_product_attention(q, torch.cat([kc, k], dim=2), torch.cat([vc, v], dim=2),
                                           attn_mask=mask, scale=self.scale)            # [1, KV, G, D]
        h = h + self.o(o.reshape(1, H * D))
        return self.mlp(h), k, v


class FastG5LM(nn.Module):
    """The shared LLM weights."""

    def __init__(self, model: nn.Module):
        super().__init__()
        inner = model.model if hasattr(model, "model") else model
        lm = inner.language_model
        tc = model.config.text_config
        self.embed = lm.embed_tokens
        self.layers = nn.ModuleList([_G5Layer(l, float(tc.residual_multiplier)) for l in lm.layers])
        self.eps = lm.norm.variance_epsilon
        self.register_buffer("wn", lm.norm.weight.detach().float().clone())
        self.lm_head = _cat_linear([model.lm_head])
        self.emb_mult = float(tc.embedding_multiplier)
        rot = lm.rotary_emb
        self.register_buffer("inv_freq", rot.inv_freq.detach().float().clone())
        self.attn_scaling = float(rot.attention_scaling)
        self.L, self.KV, self.D = len(self.layers), self.layers[0].KV, self.layers[0].D

    def rope(self, pos):
        """pos [T] (int) -> cos, sin [1, 1, T, D] in the activation dtype (YaRN scaling included)."""
        f = pos.to(torch.float32).view(-1, 1) * self.inv_freq.view(1, -1)
        e = torch.cat([f, f], dim=-1)
        return ((e.cos() * self.attn_scaling).to(DT).view(1, 1, -1, self.D),
                (e.sin() * self.attn_scaling).to(DT).view(1, 1, -1, self.D))

    def head(self, h):
        """h [n, d] -> argmax ids [n] (logits_scaling is a positive constant: dropped)."""
        return torch.argmax(self.lm_head(_rms(h, self.wn, self.eps)), dim=-1)


class G5StepProbe(nn.Module):
    """One plain (loop-free) decode step through every Linear of the LLM: the module
    coreai-opt quantizes; the loop module then uses `probe.lm`."""

    def __init__(self, lm: FastG5LM, m: int = 64):
        super().__init__()
        self.lm = lm
        self.m = m

    def forward(self, h):
        lm = self.lm
        cos, sin = lm.rope(torch.zeros(1, dtype=torch.int32, device=h.device))
        kc = torch.zeros(1, lm.KV, self.m, lm.D, dtype=h.dtype, device=h.device)
        mask = torch.ones(1, 1, 1, self.m + 1, dtype=torch.bool, device=h.device)
        for layer in lm.layers:
            h, _, _ = layer.step(h, cos, sin, kc, kc, mask)
        return lm.head(h)


class FastG5DecodeForCoreAI(nn.Module):
    """decode_g5_<F> (see the module docstring)."""

    def __init__(self, lm: FastG5LM, audio_rows: int, pre_ids: list[int], post_ids: list[int],
                 max_new: int, eos: int):
        super().__init__()
        self.lm = lm
        self.R, self.Pn, self.Qn = audio_rows, len(pre_ids), len(post_ids)
        self.B = self.Pn + self.R + self.Qn                         # prefill length (fixed)
        self.N = max_new
        self.M = self.B + max_new                                   # cache rows
        self.eos = eos
        self.register_buffer("pre_ids", torch.tensor(pre_ids, dtype=torch.int64))
        self.register_buffer("post_ids", torch.tensor(post_ids, dtype=torch.int64))
        self.register_buffer("arangeB", torch.arange(self.B, dtype=torch.int32))
        self.register_buffer("arangeM", torch.arange(self.M, dtype=torch.int32))
        self.register_buffer("arangeN", torch.arange(self.N, dtype=torch.int32))
        self.register_buffer("arangeW", torch.arange(REPEAT_WINDOW, dtype=torch.int32))
        self.register_buffer("causal", torch.ones(self.B, self.B, dtype=torch.bool).tril().view(1, 1, self.B, self.B))

    def _prefill(self, audio, rows):
        """-> (first token [1] i32, prompt_len [1] i32, kc, vc [L, KV, M, D])."""
        lm = self.lm
        Pn, R, B = self.Pn, self.R, self.B
        src = torch.cat([lm.embed(self.pre_ids).to(DT), audio[0].to(DT), lm.embed(self.post_ids).to(DT)], dim=0)  # [B, d]
        # [pre ; audio[:rows] ; post ; pad]: positions past pre + rows read from R - rows further on
        idx = torch.where(self.arangeB < Pn + rows, self.arangeB, self.arangeB + (R - rows))
        idx = torch.clamp(idx, max=B - 1).to(torch.int64)
        h = (torch.index_select(src, 0, idx) * lm.emb_mult).unsqueeze(0)                         # [1, B, d]
        cos, sin = lm.rope(self.arangeB)
        ks, vs = [], []
        for layer in lm.layers:
            h, k, v = layer.prefill(h, cos, sin, self.causal)
            ks.append(k)
            vs.append(v)
        plen = rows + (Pn + self.Qn)
        last = torch.index_select(h[0], 0, (plen - 1).to(torch.int64))                          # [1, d]
        first = lm.head(last).to(torch.int32)
        pad = torch.zeros(lm.L, lm.KV, self.M - B, lm.D, dtype=DT, device=h.device)
        kc = torch.cat([torch.cat(ks, 0), pad], dim=2)
        vc = torch.cat([torch.cat(vs, 0), pad], dim=2)
        return first, plen.to(torch.int32), kc, vc

    def forward(self, audio_embeds, rows):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, M, N = lm.L, lm.KV, lm.D, self.M, self.N
        eos, W = self.eos, REPEAT_WINDOW
        arange_m, arange_n, arange_w = self.arangeM, self.arangeN, self.arangeW

        first, plen, kc0, vc0 = self._prefill(audio_embeds, rows)

        def cond(n, stop, seq, kc, vc):
            return ((n < N) & (stop == 0)).any()

        def body(n, stop, seq, kc, vc):
            # seq[n-1] is the pending token; it runs at position plen + n - 1
            pos = plen + n - 1
            tok = torch.gather(seq, 0, (n - 1).to(torch.int64)).to(torch.int64)
            h = lm.embed(tok).to(DT) * lm.emb_mult                                              # [1, d]
            cos, sin = lm.rope(pos)
            mask = torch.cat([(arange_m < pos).view(1, 1, 1, M), torch.ones(1, 1, 1, 1, dtype=torch.bool, device=h.device)], dim=-1)
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                h, k, v = layer.step(h, cos, sin, kc[li:li + 1], vc[li:li + 1], mask)
                nks.append(k)
                nvs.append(v)
            nxt = lm.head(h).to(torch.int32)                                                    # [1]
            idx = pos.view(1, 1, 1, 1).expand(L, KV, 1, D).to(torch.int64)
            kc = kc.scatter(2, idx, torch.cat(nks, 0))
            vc = vc.scatter(2, idx, torch.cat(nvs, 0))
            seq = torch.where(arange_n == n, nxt, seq)
            # the engine's repetition guard looks at the W tokens BEFORE the pending one:
            # seq[n-W .. n-1] (only once n >= W)
            win = torch.gather(seq, 0, torch.clamp(arange_w + (n - W), min=0).to(torch.int64))
            rep = ((win[1:] == win[:-1]).all() | (win[2:] == win[:-2]).all() | (win[3:] == win[:-3]).all())
            rep = rep.view(1) & (n >= W)
            stop = ((nxt == eos) | rep).to(torch.int32)
            return n + 1, stop, seq, kc, vc

        seq0 = torch.where(arange_n == 0, first, torch.zeros(N, dtype=torch.int32, device=first.device))
        init = (torch.ones(1, dtype=torch.int32, device=first.device), (first == eos).to(torch.int32), seq0, kc0, vc0)
        n, _, seq, _, _ = while_loop(cond, body, init)
        return seq, n


def decode_example(m: FastG5DecodeForCoreAI):
    return (torch.zeros(1, m.R, m.lm.layers[0].qkv.in_features, dtype=DT), torch.tensor([m.R], dtype=torch.int32))


DECODE_INPUTS = ["audio_embeds", "rows"]
DECODE_OUTPUTS = ["seq", "n"]


def quantize_int8_b32(module: nn.Module, example: tuple, block: int = 32) -> nn.Module:
    """int8 weights, one scale per `block` input channels, on every Linear."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    spec = QuantizationSpec(dtype=torch.int8, qscheme=QuantizationScheme.SYMMETRIC,
                            granularity=PerBlockGranularity(axis=None, block_size=block))
    cfg = QuantizerConfig(global_config=ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None,
                                                              op_state_spec={"weight": spec}),
                          execution_mode=ExecutionMode.EAGER)
    for n, m in module.named_modules():
        if n and not list(m.children()) and not isinstance(m, nn.Linear):
            cfg.set_module_name(n, None)
    q = Quantizer(module, cfg)
    q.prepare(example)
    out = q.finalize()
    return out if out is not None else module


# coreai-torch 0.4.4 while_loop / cond body fixes (copied from convert/whisper/whisper_convert/fast.py)
def _patch_branch_conversion():
    """coreai-torch 0.4.4: `convert_branch_subgraph` (the bodies of cond/while_loop)
    does not unpack multi-result lowerings (an `OpResultList`, e.g. native_layer_norm),
    so the following getitem receives the whole list and the next op fails
    ("'OpResultList' object has no attribute 'type'"). The top-level converter
    handles them; wrap the resolvers the branch converter is given to do the same."""
    import coreai_torch._aten_to_core as A
    from coreai._compiler.ir import OpResultList

    if getattr(A.convert_branch_subgraph, "_voixful_patched", False):
        return
    orig = A.convert_branch_subgraph

    def wrap(d):
        if not d:
            return d

        def w(f):
            def g(*a, **kw):
                r = f(*a, **kw)
                return list(r) if isinstance(r, OpResultList) else r
            return g
        return {k: w(v) for k, v in d.items()}

    def nested(higher, branch_module):
        # a cond / while_loop nested in a branch keeps its subgraphs on the BRANCH module
        # (coreai-torch looks them up on the top-level module: "no attribute 'true_graph_0'")
        def w(f):
            def g(values, node, *, graph_module, user_defined_resolver=None):
                return f(values, node, graph_module=branch_module, user_defined_resolver=user_defined_resolver)
            return g
        return {k: w(v) for k, v in higher.items()}

    def patched(branch_module, operand_values, graph_module, aten, higher, user=None, custom=None):
        return orig(branch_module, operand_values, graph_module, wrap(aten), nested(higher, branch_module),
                    wrap(user), wrap(custom))

    patched._voixful_patched = True
    A.convert_branch_subgraph = patched


def add_fn(converter, module: nn.Module, example: tuple, name: str, inputs: list[str], outputs: list[str]):
    import coreai_torch

    converter.add_pytorch_module(
        module,
        export_fn=lambda m: torch.export.export(m, args=example).run_decompositions(coreai_torch.get_decomp_table()),
        input_names=inputs, output_names=outputs, entrypoint_name=name)
