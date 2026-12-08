"""torch.export-friendly wrappers for Cohere Transcribe 2 (`cohere_asr_v2`).

Attention encoder-decoder: a FastConformer encoder (RoPE, QK RMSNorm, SwiGLU,
RMSNorm; conv subsampling x8) and a small Transformer decoder (self-attention
with grouped-query K/V, cross-attention over the encoder, SwiGLU). One exporter
serves Nano (24 x 768 encoder, 4-layer decoder) and 2.0 (48 x 1280, 8-layer);
every number is read from the checkpoint config.

Split (mirrors the runtime call sequence):

  encode_<F>    : (mel [1, 128, F] f32, length [1] i32)
                  -> (cross_k, cross_v) [L, H, T_MAX, D] f16
                  conformer encoder + projector to the decoder width + every
                  decoder layer's cross-attention K/V (k_norm applied), zero-padded
                  from this window's T = ceil(F/8) frames to T_MAX (the largest
                  window's), so one step graph serves every window.
  step_cohere2  : (tok [1] i32, pos [1] i32, enc_len [1] i32, cross_k, cross_v)
                  + k_cache / v_cache STATES [L, KV, MAX_SEQ, D] f16
                  -> next token [1] i32 (greedy argmax in-graph)

The host runs `step_cohere2` over the 6 prompt tokens (positions 0..5), then
feeds each argmax back until <|endoftext|>.

`mel` is the processor's normalized log-mel (host-computed, zero past the real
frames). `length` (real mel frames) drives in-graph masks that make a padded
window match HF's unpadded forward on every real frame, exactly as HF masks a
padded batch: the subsampler zeroes padded time steps after every conv, the
attention masks padded keys, the conv module zeroes padded frames before the
depthwise conv, and the decoder's cross-attention masks keys >= enc_len.

Core AI notes (lessons from the Qwen3-ASR / Granite 5 ports):
  * decode KV caches are Core AI states written with a one-hot blend (no
    index_put); cross K/V are plain inputs (torch.export bakes read-only
    buffers as constants, so they cannot be states);
  * grouped-query attention expands K/V with a 4-D repeat_interleave; no 5-D
    reshapes;
  * RMSNorm squares values that reach ~900 in the encoder's last blocks, which
    overflows fp16 (GPU / ANE compute). Each norm pre-scales its input by a
    calibrated power of two (exact in fp32; see `calibrate_norm_scales`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

MAX_SEQ = 512            # decoder positions (generation_config max_length = 512)
MASK_NEG = -1.0e4        # fp16-safe additive "minus infinity"

KV_CACHE_DTYPE = torch.float16
KV_CACHE_DTYPE_STR = "float16"


def enc_frames(mel_frames: int, factor: int = 8) -> int:
    """Encoder frames for `mel_frames` (HF `_get_subsampling_output_length`: three
    k3/s2/p1 convs, each (n - 1) // 2 + 1)."""
    n = mel_frames
    for _ in range(int(math.log2(factor))):
        n = (n - 1) // 2 + 1
    return n


# ================================ fp16-safe RMSNorm ===========================

PRESCALE_ATTR = "_c2_prescale"
_PEAKS: dict[int, float] | None = None   # set while calibrating (id(norm) -> max|x|)


def rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """HF CohereAsrV2RMSNorm with an optional power-of-two input pre-scale s
    (attribute on the norm module, set by `calibrate_norm_scales`).

    x * rsqrt(mean(x^2) + eps) is scale-invariant up to eps, so
    (x / s) * rsqrt(mean((x / s)^2) + eps / s^2) is exact in fp32 and keeps the
    squares inside fp16 range on GPU / ANE."""
    if _PEAKS is not None:
        _PEAKS[id(norm)] = max(_PEAKS.get(id(norm), 0.0), float(x.detach().abs().max()))
    s = getattr(norm, PRESCALE_ATTR, 1.0)
    eps = norm.variance_epsilon
    if s != 1.0:
        x = x * (1.0 / s)
        eps = eps / (s * s)
    v = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return v * norm.weight


def calibrate_norm_scales(model: nn.Module, run, target: float = 16.0) -> dict[str, float]:
    """Run `run()` (the export wrappers, which call `rms_norm`) recording each
    norm's input peak, then pick per norm the smallest power of two s >= 1 with
    max|x| / s <= target (squares <= 256, far inside fp16's 65504)."""
    global _PEAKS
    norms = {name: m for name, m in model.named_modules()
             if type(m).__name__ == "CohereAsrV2RMSNorm"}
    _PEAKS = {}
    try:
        run()
        peaks = dict(_PEAKS)
    finally:
        _PEAKS = None
    scales = {}
    for name, m in norms.items():
        s = 1.0
        while peaks.get(id(m), 0.0) / s > target:
            s *= 2.0
        setattr(m, PRESCALE_ATTR, s)
        scales[name] = s
    return scales


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def _rope_tables(theta: float, head_dim: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    freqs = torch.outer(torch.arange(n, dtype=torch.float64), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().float(), emb.sin().float()


# ==================================== encoder ================================

class Cohere2EncoderForCoreAI(nn.Module):
    """(mel [1,128,F], length [1] i32) -> (cross_k, cross_v) [L, H, T_MAX, D] f16."""

    def __init__(self, model: nn.Module, frames: int, t_max: int):
        super().__init__()
        inner = model.model
        self.frames = frames
        self.encoder = inner.encoder
        self.projector = inner.multi_modal_projector
        # only the decoder's cross-attention modules (their k/v projections run
        # here); palettized at the decoder's level, see convert.py
        self.cross = nn.ModuleList([layer.encoder_attn for layer in inner.decoder.layers])
        ecfg = model.config.encoder_config
        dcfg = model.config.decoder_config
        self.n_mels = ecfg.num_mel_bins
        self.e_heads = ecfg.num_attention_heads
        self.e_hd = ecfg.hidden_size // ecfg.num_attention_heads
        self.d_heads = dcfg.num_attention_heads
        self.d_hd = dcfg.head_dim
        self.T = enc_frames(frames, ecfg.subsampling_factor)
        self.t_max = t_max
        assert self.T <= t_max
        cos, sin = _rope_tables(ecfg.rope_parameters["rope_theta"], self.e_hd, self.T)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        # time-index rows for the three subsampling stages + the encoder frames
        sizes = [frames]
        for _ in range(3):
            sizes.append((sizes[-1] - 1) // 2 + 1)
        self.stage_sizes = sizes
        for i, n in enumerate(sizes):
            self.register_buffer(f"ar{i}", torch.arange(n, dtype=torch.int32))

    def _mask(self, i: int, length: torch.Tensor) -> torch.Tensor:
        return getattr(self, f"ar{i}") < length.reshape(1)          # [n] bool

    def _subsample(self, mel: torch.Tensor, length: torch.Tensor):
        sub = self.encoder.subsampler
        x = mel.transpose(1, 2)                                       # [1,F,128]
        m0 = self._mask(0, length)
        x = torch.where(m0.view(1, -1, 1), x, torch.zeros_like(x))
        h = x.unsqueeze(1)                                            # [1,1,F,128]
        cur = length.reshape(1)
        stage = 0
        for layer in sub.layers:
            h = layer(h)
            if isinstance(layer, nn.Conv2d):
                if layer.stride != (1, 1):
                    cur = torch.div(cur - 1, 2, rounding_mode="floor") + 1
                    stage += 1
                m = getattr(self, f"ar{stage}") < cur
                h = torch.where(m.view(1, 1, -1, 1), h, torch.zeros_like(h))
        b, c, t, f = h.shape
        h = h.transpose(1, 2).reshape(b, t, c * f)
        return sub.linear(h), cur                                     # [1,T,hidden], [1]

    def _attn(self, attn, x, keymask):
        T = x.shape[1]
        q = attn.q_proj(x).view(1, T, self.e_heads, self.e_hd)
        k = attn.k_proj(x).view(1, T, self.e_heads, self.e_hd)
        v = attn.v_proj(x).view(1, T, self.e_heads, self.e_hd)
        q = rms_norm(attn.q_norm, q).transpose(1, 2)
        k = rms_norm(attn.k_norm, k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _rope(q, self.rope_cos, self.rope_sin)
        k = _rope(k, self.rope_cos, self.rope_sin)
        s = torch.matmul(q, k.transpose(-1, -2)) * (self.e_hd ** -0.5) + keymask
        p = torch.softmax(s, dim=-1)
        o = torch.matmul(p, v).transpose(1, 2).reshape(1, T, self.e_heads * self.e_hd)
        return attn.o_proj(o)

    @staticmethod
    def _conv(conv, x, valid):
        h = conv.pointwise_conv1(x.transpose(1, 2))
        h = F.glu(h, dim=1)
        h = torch.where(valid.view(1, 1, -1), h, torch.zeros_like(h))
        h = conv.depthwise_conv(h)
        h = conv.norm(h)
        h = conv.activation(h)
        return conv.pointwise_conv2(h).transpose(1, 2)

    @staticmethod
    def _ff(ff, x):
        return ff.down_proj(ff.act_fn(ff.gate_proj(x)) * ff.up_proj(x))

    def forward(self, mel: torch.Tensor, length: torch.Tensor):
        enc = self.encoder
        h, enc_len = self._subsample(mel, length)
        valid = self.ar3 < enc_len                                    # [T] bool
        keymask = torch.where(valid, 0.0, MASK_NEG).to(h.dtype).view(1, 1, 1, self.T)
        for blk in enc.layers:
            h = h + 0.5 * self._ff(blk.feed_forward1, rms_norm(blk.norm_feed_forward1, h))
            h = h + self._attn(blk.self_attn, rms_norm(blk.norm_self_att, h), keymask)
            h = h + self._conv(blk.conv, rms_norm(blk.norm_conv, h), valid)
            h = h + 0.5 * self._ff(blk.feed_forward2, rms_norm(blk.norm_feed_forward2, h))
        h = rms_norm(enc.out_norm, h)
        e = self.projector(h)                                         # [1,T,dec_hidden]
        ks, vs = [], []
        for ca in self.cross:
            k = rms_norm(ca.k_norm, ca.k_proj(e).view(1, self.T, self.d_heads, self.d_hd))
            v = ca.v_proj(e).view(1, self.T, self.d_heads, self.d_hd)
            ks.append(k.transpose(1, 2))                              # [1,H,T,D]
            vs.append(v.transpose(1, 2))
        ck = torch.cat(ks, dim=0)                                     # [L,H,T,D]
        cv = torch.cat(vs, dim=0)
        if self.t_max > self.T:
            pad = torch.zeros(ck.shape[0], ck.shape[1], self.t_max - self.T, ck.shape[3], dtype=ck.dtype)
            ck = torch.cat([ck, pad], dim=2)
            cv = torch.cat([cv, pad], dim=2)
        return ck.to(KV_CACHE_DTYPE), cv.to(KV_CACHE_DTYPE)


# ==================================== decoder ================================

class Cohere2StepForCoreAI(nn.Module):
    """One AR decoder step: token at position `pos`; one-hot cache write; mask
    idx <= pos; cross-attention over the first `enc_len` encoder frames."""

    def __init__(self, model: nn.Module, t_max: int):
        super().__init__()
        dec = model.model.decoder
        cfg = model.config.decoder_config
        self.dec = dec
        self.lm_head = model.proj_out
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.hidden = cfg.hidden_size
        self.t_max = t_max
        cos, sin = _rope_tables(cfg.rope_parameters["rope_theta"], self.hd, MAX_SEQ)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        shape = (self.n_layers, self.n_kv, MAX_SEQ, self.hd)
        self.register_buffer("k_cache", torch.zeros(shape, dtype=KV_CACHE_DTYPE))
        self.register_buffer("v_cache", torch.zeros(shape, dtype=KV_CACHE_DTYPE))
        self.register_buffer("arangeS", torch.arange(MAX_SEQ, dtype=torch.int32))
        self.register_buffer("arangeT", torch.arange(t_max, dtype=torch.int32))

    def _mlp(self, m, x):
        return m.down_proj(m.act_fn(m.gate_proj(x)) * m.up_proj(x))

    def forward(self, tok, pos, enc_len, cross_k, cross_v):
        p = pos.to(torch.int64).reshape(1)
        x = self.dec.embed_tokens(tok.to(torch.int64)).view(1, 1, self.hidden)
        cos = F.embedding(p, self.rope_cos)                           # [1,D]
        sin = F.embedding(p, self.rope_sin)
        onehot = (self.arangeS == pos.reshape(1)).to(KV_CACHE_DTYPE).view(1, MAX_SEQ, 1)
        inv = 1 - onehot
        selfmask = torch.where(
            self.arangeS.view(1, 1, 1, MAX_SEQ) <= pos.reshape(1, 1, 1, 1),
            torch.zeros(1, dtype=x.dtype), torch.full((1,), MASK_NEG, dtype=x.dtype))
        crossmask = torch.where(
            self.arangeT.view(1, 1, 1, self.t_max) < enc_len.reshape(1, 1, 1, 1),
            torch.zeros(1, dtype=x.dtype), torch.full((1,), MASK_NEG, dtype=x.dtype))
        rep = self.n_heads // self.n_kv
        scale = self.hd ** -0.5
        for li, layer in enumerate(self.dec.layers):
            # --- self-attention (GQA, cached) ---
            sa = layer.self_attn
            h = rms_norm(layer.input_layernorm, x)
            q = rms_norm(sa.q_norm, sa.q_proj(h).view(1, 1, self.n_heads, self.hd)).transpose(1, 2)
            k = rms_norm(sa.k_norm, sa.k_proj(h).view(1, 1, self.n_kv, self.hd)).transpose(1, 2)
            v = sa.v_proj(h).view(1, 1, self.n_kv, self.hd).transpose(1, 2)
            q = _rope(q, cos, sin)
            k = _rope(k, cos, sin)
            self.k_cache[li] = self.k_cache[li] * inv + (k.to(KV_CACHE_DTYPE) * onehot)[0]
            self.v_cache[li] = self.v_cache[li] * inv + (v.to(KV_CACHE_DTYPE) * onehot)[0]
            kr = self.k_cache[li].unsqueeze(0).repeat_interleave(rep, dim=1)   # [1,H,S,D]
            vr = self.v_cache[li].unsqueeze(0).repeat_interleave(rep, dim=1)
            s = torch.matmul(q.to(KV_CACHE_DTYPE), kr.transpose(-1, -2)).float() * scale + selfmask
            pr = torch.softmax(s, dim=-1).to(KV_CACHE_DTYPE)
            o = torch.matmul(pr, vr).float().transpose(1, 2).reshape(1, 1, self.n_heads * self.hd)
            x = x + sa.o_proj(o)
            # --- cross-attention (precomputed K/V) ---
            ca = layer.encoder_attn
            h = rms_norm(layer.post_attention_layernorm, x)
            q = rms_norm(ca.q_norm, ca.q_proj(h).view(1, 1, self.n_heads, self.hd)).transpose(1, 2)
            ck = cross_k[li].unsqueeze(0)                             # [1,H,T,D]
            cv = cross_v[li].unsqueeze(0)
            s = torch.matmul(q.to(KV_CACHE_DTYPE), ck.transpose(-1, -2)).float() * scale + crossmask
            pr = torch.softmax(s, dim=-1).to(KV_CACHE_DTYPE)
            o = torch.matmul(pr, cv).float().transpose(1, 2).reshape(1, 1, self.n_heads * self.hd)
            x = x + ca.o_proj(o)
            # --- SwiGLU ---
            x = x + self._mlp(layer.mlp, rms_norm(layer.final_layernorm, x))
        x = rms_norm(self.dec.norm, x)
        logits = self.lm_head(x.view(1, self.hidden))
        return torch.argmax(logits, dim=-1).to(torch.int32)


class Cohere2DecodeForCoreAI(nn.Module):
    """K unrolled greedy decoder steps per dispatch, functional K/V cache —
    built from primitive ops (the reference for, and base of,
    `Cohere2FastDecodeForCoreAI`, which is what ships).

    (toks [K] i32, nforced [1] i32, pos [1] i32, enc_len [1] i32,
     cross_k, cross_v [L,H,T,D] f16, k_cache, v_cache [L,KV,S,D] f16)
        -> (tokens [K] i32, new_k, new_v [L,KV,K,D] f16)

    Step j runs position pos + j. Its input token is toks[j] for j < nforced
    (forced: the prompt, or a known prefix) and otherwise step j-1's in-graph
    argmax, so one dispatch both prefills and generates. tokens[j] is the argmax
    after step j (the prediction for position pos + j + 1).

    The caches are plain read-only INPUTS (no in-graph state writes): step j
    attends cache rows < pos plus this dispatch's own keys 0..j, and the K new
    rows come back as outputs for the host to copy into the cache at pos. That
    avoids both the per-step full-cache one-hot blend and Core AI state
    round-trips, and keeps the graph free of state writes (which mis-lowered in
    deep graphs on Canary).
    """

    def __init__(self, model: nn.Module, t_max: int, k: int):
        super().__init__()
        dec = model.model.decoder
        cfg = model.config.decoder_config
        self.dec = dec
        self.lm_head = model.proj_out
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.hidden = cfg.hidden_size
        self.t_max = t_max
        self.k = k
        # rows past MAX_SEQ keep a dispatch that straddles the cap well-defined
        # (the host discards anything at or beyond MAX_SEQ)
        cos, sin = _rope_tables(cfg.rope_parameters["rope_theta"], self.hd, MAX_SEQ + k)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.register_buffer("arangeS", torch.arange(MAX_SEQ, dtype=torch.int32))
        self.register_buffer("arangeT", torch.arange(t_max, dtype=torch.int32))
        self.register_buffer("arangeK", torch.arange(k, dtype=torch.int32))

    def _mlp(self, m, x):
        return m.down_proj(m.act_fn(m.gate_proj(x)) * m.up_proj(x))

    def forward(self, toks, nforced, pos, enc_len, cross_k, cross_v, k_cache, v_cache):
        K = self.k
        neg = torch.full((1,), MASK_NEG, dtype=torch.float32)
        zero = torch.zeros(1, dtype=torch.float32)
        cachemask = torch.where(self.arangeS.view(1, 1, 1, MAX_SEQ) < pos.reshape(1, 1, 1, 1), zero, neg)
        crossmask = torch.where(
            self.arangeT.view(1, 1, 1, self.t_max) < enc_len.reshape(1, 1, 1, 1), zero, neg)
        forced = self.arangeK < nforced.reshape(1)                    # [K] bool
        rep = self.n_heads // self.n_kv
        scale = self.hd ** -0.5
        # per layer: this dispatch's new K/V rows so far, each [1,KV,1,D]
        new_k: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        new_v: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        outs = []
        prev = toks[0:1].to(torch.int64)
        for j in range(K):
            tok = toks[j:j + 1].to(torch.int64) if j == 0 else torch.where(
                forced[j:j + 1], toks[j:j + 1].to(torch.int64), prev)
            p = pos.to(torch.int64).reshape(1) + j
            x = self.dec.embed_tokens(tok).view(1, 1, self.hidden)
            cos = F.embedding(p, self.rope_cos)
            sin = F.embedding(p, self.rope_sin)
            for li, layer in enumerate(self.dec.layers):
                sa = layer.self_attn
                h = rms_norm(layer.input_layernorm, x)
                q = rms_norm(sa.q_norm, sa.q_proj(h).view(1, 1, self.n_heads, self.hd)).transpose(1, 2)
                k = rms_norm(sa.k_norm, sa.k_proj(h).view(1, 1, self.n_kv, self.hd)).transpose(1, 2)
                v = sa.v_proj(h).view(1, 1, self.n_kv, self.hd).transpose(1, 2)
                q = _rope(q, cos, sin)
                k = _rope(k, cos, sin)
                new_k[li].append(k.to(KV_CACHE_DTYPE))
                new_v[li].append(v.to(KV_CACHE_DTYPE))
                kl = torch.cat([k_cache[li].unsqueeze(0)] + new_k[li], dim=2)   # [1,KV,S+j+1,D]
                vl = torch.cat([v_cache[li].unsqueeze(0)] + new_v[li], dim=2)
                kr = kl.repeat_interleave(rep, dim=1)                            # [1,H,S+j+1,D]
                vr = vl.repeat_interleave(rep, dim=1)
                mask = torch.cat([cachemask, torch.zeros(1, 1, 1, j + 1)], dim=-1)
                s = torch.matmul(q.to(KV_CACHE_DTYPE), kr.transpose(-1, -2)).float() * scale + mask
                pr = torch.softmax(s, dim=-1).to(KV_CACHE_DTYPE)
                o = torch.matmul(pr, vr).float().transpose(1, 2).reshape(1, 1, self.n_heads * self.hd)
                x = x + sa.o_proj(o)
                ca = layer.encoder_attn
                h = rms_norm(layer.post_attention_layernorm, x)
                q = rms_norm(ca.q_norm, ca.q_proj(h).view(1, 1, self.n_heads, self.hd)).transpose(1, 2)
                ck = cross_k[li].unsqueeze(0)
                cv = cross_v[li].unsqueeze(0)
                s = torch.matmul(q.to(KV_CACHE_DTYPE), ck.transpose(-1, -2)).float() * scale + crossmask
                pr = torch.softmax(s, dim=-1).to(KV_CACHE_DTYPE)
                o = torch.matmul(pr, cv).float().transpose(1, 2).reshape(1, 1, self.n_heads * self.hd)
                x = x + ca.o_proj(o)
                x = x + self._mlp(layer.mlp, rms_norm(layer.final_layernorm, x))
            x = rms_norm(self.dec.norm, x)
            logits = self.lm_head(x.view(1, self.hidden))
            prev = torch.argmax(logits, dim=-1)                      # [1] int64
            outs.append(prev)
        tokens = torch.cat(outs).to(torch.int32)                      # [K]
        nk = torch.cat([torch.cat(r, dim=2) for r in new_k], dim=0)   # [L,KV,K,D]
        nv = torch.cat([torch.cat(r, dim=2) for r in new_v], dim=0)
        return tokens, nk, nv


class Cohere2FastDecodeForCoreAI(Cohere2DecodeForCoreAI):
    """`Cohere2DecodeForCoreAI` built from Core AI composite ops: every RMSNorm
    is a `coreai_torch` `RMSNormImpl` and every attention an `SDPA` (grouped
    query handled inside), which the converter keeps as single fused ops
    (`rms_norm`, `scaled_dot_product_attention`) instead of ~6 / ~10 primitive
    ops each. Same I/O and math. Stage with `export.add_fast_decode`; built
    by `decoder.py` with fp16 weights and activations."""

    def __init__(self, model: nn.Module, t_max: int, k: int):
        super().__init__(model, t_max, k)
        from coreai_torch.composite_ops import SDPA, RMSNormImpl

        self._norm_ids: dict[int, str] = {}
        norms = nn.ModuleDict()
        for name, m in model.model.decoder.named_modules():
            if type(m).__name__ == "CohereAsrV2RMSNorm":
                s = getattr(m, PRESCALE_ATTR, 1.0)
                key = name.replace(".", "_") or "root"
                norms[key] = RMSNormImpl(eps=m.variance_epsilon / (s * s))
                self._norm_ids[id(m)] = key
        self.norms = norms
        self.self_sdpa = SDPA(scale=self.hd ** -0.5)
        self.cross_sdpa = SDPA(scale=self.hd ** -0.5)

    def _norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        s = getattr(norm, PRESCALE_ATTR, 1.0)
        if s != 1.0:
            x = x * (1.0 / s)
        return self.norms[self._norm_ids[id(norm)]](x, norm.weight)

    def forward(self, toks, nforced, pos, enc_len, cross_k, cross_v, k_cache, v_cache):
        K = self.k
        H, KV, D = self.n_heads, self.n_kv, self.hd
        cache_ok = (self.arangeS < pos.reshape(1)).view(1, 1, 1, MAX_SEQ)                # bool
        cross_ok = (self.arangeT < enc_len.reshape(1)).view(1, 1, 1, self.t_max)
        forced = self.arangeK < nforced.reshape(1)
        new_k = [[] for _ in range(self.n_layers)]
        new_v = [[] for _ in range(self.n_layers)]
        outs = []
        prev = toks[0:1].to(torch.int64)
        for j in range(K):
            tok = toks[j:j + 1].to(torch.int64) if j == 0 else torch.where(
                forced[j:j + 1], toks[j:j + 1].to(torch.int64), prev)
            p = pos.to(torch.int64).reshape(1) + j
            x = self.dec.embed_tokens(tok).view(1, 1, self.hidden)
            cos = F.embedding(p, self.rope_cos)
            sin = F.embedding(p, self.rope_sin)
            mask = torch.cat([cache_ok, torch.ones(1, 1, 1, j + 1, dtype=torch.bool)], dim=-1)
            for li, layer in enumerate(self.dec.layers):
                sa = layer.self_attn
                h = self._norm(layer.input_layernorm, x)
                q = self._norm(sa.q_norm, sa.q_proj(h).view(1, 1, H, D)).transpose(1, 2)
                k = self._norm(sa.k_norm, sa.k_proj(h).view(1, 1, KV, D)).transpose(1, 2)
                v = sa.v_proj(h).view(1, 1, KV, D).transpose(1, 2)
                q = _rope(q, cos, sin)
                k = _rope(k, cos, sin)
                new_k[li].append(k.to(KV_CACHE_DTYPE))
                new_v[li].append(v.to(KV_CACHE_DTYPE))
                kl = torch.cat([k_cache[li].unsqueeze(0)] + new_k[li], dim=2)   # [1,KV,S+j+1,D]
                vl = torch.cat([v_cache[li].unsqueeze(0)] + new_v[li], dim=2)
                o = self.self_sdpa(q.to(KV_CACHE_DTYPE), kl, vl, mask)           # [1,H,1,D]
                x = x + sa.o_proj(o.to(x.dtype).transpose(1, 2).reshape(1, 1, H * D))
                ca = layer.encoder_attn
                h = self._norm(layer.post_attention_layernorm, x)
                q = self._norm(ca.q_norm, ca.q_proj(h).view(1, 1, H, D)).transpose(1, 2)
                o = self.cross_sdpa(q.to(KV_CACHE_DTYPE), cross_k[li].unsqueeze(0),
                                    cross_v[li].unsqueeze(0), cross_ok)
                x = x + ca.o_proj(o.to(x.dtype).transpose(1, 2).reshape(1, 1, H * D))
                x = x + self._mlp(layer.mlp, self._norm(layer.final_layernorm, x))
            x = self._norm(self.dec.norm, x)
            logits = self.lm_head(x.view(1, self.hidden))
            prev = torch.argmax(logits, dim=-1)
            outs.append(prev)
        tokens = torch.cat(outs).to(torch.int32)
        nk = torch.cat([torch.cat(r, dim=2) for r in new_k], dim=0)
        nv = torch.cat([torch.cat(r, dim=2) for r in new_v], dim=0)
        return tokens, nk, nv


class Cohere2CrossKVForCoreAI(nn.Module):
    """The cross-attention K/V projections alone — a palettization handle so they
    are compressed at the DECODER's level (they feed decoder attention), not the
    encoder's. Never exported."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.cross = nn.ModuleList([layer.encoder_attn for layer in model.model.decoder.layers])

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return sum(ca.k_proj(e).sum() + ca.v_proj(e).sum() for ca in self.cross)
