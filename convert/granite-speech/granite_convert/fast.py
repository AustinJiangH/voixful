"""Granite Speech 4.1 2B NAR v2 graphs (`--graph v2`): the Parakeet / Cohere 2
encoder recipe applied to both functions, same I/O contract as models.py:

  encode_<F>  : audio [1, F*320] f32 -> (audio_embeds [1, F/5, 2048] f16, ctc_ids [1, F/4] i32)
  edit_<A>_<U>: (audio_embeds [1, A, 2048] f16, text_ids [1, U] i32, attn_mask [1, A+U] f32)
                -> ids [1, U] i32

Encoder (16-layer conformer, Shaw relative positions, 200-frame blocks):
  - fp16 activations; the front-end and both softmaxes over the mid CTC head stay fp32;
  - q and kv projections fused into one Linear; block attention is ONE composite
    SDPA over [blocks, H, 200, D] with the Shaw term (q . rel) as the additive mask;
  - the 1x1 up/down convs become Linears (int8 Conv1d fails to specialize on the GPU),
    BatchNorm is folded into the depthwise conv, the 0.5 FFN factor into down_proj.
Editor (40-layer bidirectional Granite LLM):
  - fp16 activations; RMSNorm as the composite `rms_norm` (fp32 accumulation);
    attention as the composite SDPA (grouped-query handled inside);
  - q/k/v and gate/up fused; residual_multiplier folded into o_proj and down_proj;
    RoPE cos/sin precomputed for the function's fixed length;
  - the tied lm_head runs on the text segment only, argmax in-graph
    (logits_scaling is a positive constant, so it is dropped).
Weights: int8 with one scale per 32 input channels on every Linear
(`quantize_int8_b32`); the depthwise convs, LayerNorms, the projector's query /
position tables and the token-embedding table stay fp16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .models import GraniteMelFrontEnd

DT = torch.float16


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

    def forward(self, h):
        T = h.shape[1]
        H, D, C = self.H, self.D, self.C
        nb = T // C                                                           # windows are block multiples
        x = self.qkv(self.ln(h)).view(nb, C, 3 * H, D).transpose(1, 2)        # [nb, 3H, C, D]
        q, k, v = x[:, :H], x[:, H:2 * H], x[:, 2 * H:]
        bias = torch.matmul(q.permute(2, 0, 1, 3).reshape(C, nb * H, D), self.rel_t.to(q.dtype))
        bias = bias.view(C, nb, H, C).permute(1, 2, 0, 3)                     # [nb, H, C(q), C(k)]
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

    def forward(self, h):
        x = self.up(self.ln(h))
        a, g = x.chunk(2, dim=-1)
        x = (a * torch.sigmoid(g)).transpose(1, 2)                            # [1, C, T]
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

    def forward(self, h):
        h = h + self.ff1(h)
        h = h + self.attn(h)
        h = h + self.conv(h)
        h = h + self.ff2(h)
        return self.post_norm(h)


class FastGraniteEncoder(nn.Module):
    """Window-independent: feats [1, F, 160] f32 -> (audio_embeds [1, F/5, 2048], ctc_ids [1, F/4] i32)."""

    def __init__(self, asr_model: nn.Module):
        super().__init__()
        enc = asr_model.encoder
        cfg = enc.config
        seq = torch.arange(cfg.context_size)
        dists = torch.clamp(seq.view(-1, 1) - seq.view(1, -1), -cfg.context_size, cfg.context_size) + cfg.max_pos_emb
        self.input_linear = enc.input_linear
        self.layers = nn.ModuleList([_Block(b, dists) for b in enc.layers])
        self.out, self.out_mid, self.out_bpe = enc.out, enc.out_mid, enc.out_bpe
        self.sc_layer = cfg.self_conditioning_layer
        self.pool = cfg.bpe_pooling_window
        self.layer_indices = list(asr_model.config.encoder_layer_indices)
        self.projector = asr_model.projector
        self.downsample = asr_model.projector.config.downsample_rate
        self.emb_mult = float(asr_model.config.text_config.embedding_multiplier)
        self.dt = DT

    def forward(self, feats):
        T = feats.shape[1]
        h = self.input_linear(feats.to(self.dt))
        collected = [h]
        blank = None
        for i, layer in enumerate(self.layers, start=1):
            h = layer(h)
            if i == self.sc_layer:
                p = torch.softmax(self.out(h).float(), dim=-1)
                blank = p[:, :, 0]
                h = h + self.out_mid(p.to(self.dt))
            collected.append(h)
        w = self.pool
        importance = (1.0 - blank).view(1, T // w, w)
        weights = importance / (importance.sum(dim=-1, keepdim=True) + 1e-8)
        pooled = (h.float().view(1, T // w, w, -1) * weights.unsqueeze(-1)).sum(dim=2)
        ctc_ids = torch.argmax(self.out_bpe(pooled.to(self.dt)), dim=-1).to(torch.int32)
        multi = torch.cat([collected[i] for i in self.layer_indices], dim=-1)
        audio = self.projector(multi) / self.emb_mult
        return audio[:, : T // self.downsample], ctc_ids


class FastGraniteEncodeForCoreAI(nn.Module):
    def __init__(self, encoder: FastGraniteEncoder, frames: int):
        super().__init__()
        assert frames % 200 == 0
        self.frames = frames
        self.mel = GraniteMelFrontEnd(frames)
        self.encoder = encoder

    def forward(self, audio):
        return self.encoder(self.mel(audio))


# ---------------------------------------------------------------- editor


class _LLMLayer(nn.Module):
    def __init__(self, layer: nn.Module, residual_multiplier: float):
        super().__init__()
        from coreai_torch.composite_ops import SDPA, RMSNormImpl

        a, m = layer.self_attn, layer.mlp
        self.H = a.q_proj.out_features // a.head_dim
        self.KV = a.k_proj.out_features // a.head_dim
        self.D = a.head_dim
        self.n1 = RMSNormImpl(eps=layer.input_layernorm.variance_epsilon)
        self.w1 = nn.Parameter(layer.input_layernorm.weight.detach().clone(), requires_grad=False)
        self.n2 = RMSNormImpl(eps=layer.post_attention_layernorm.variance_epsilon)
        self.w2 = nn.Parameter(layer.post_attention_layernorm.weight.detach().clone(), requires_grad=False)
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.o = _cat_linear([a.o_proj], residual_multiplier)
        self.gate_up = _cat_linear([m.gate_proj, m.up_proj])
        self.down = _cat_linear([m.down_proj], residual_multiplier)
        self.inter = m.gate_proj.out_features
        self.sdpa = SDPA(scale=a.scaling)

    @staticmethod
    def _rope(x, cos, sin):
        half = x.shape[-1] // 2
        rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + rot * sin

    def forward(self, h, cos, sin, mask):
        L = h.shape[1]
        H, KV, D = self.H, self.KV, self.D
        x = self.qkv(self.n1(h, self.w1)).view(1, L, H + 2 * KV, D).transpose(1, 2)   # [1, H+2KV, L, D]
        q = self._rope(x[:, :H], cos, sin)
        k = self._rope(x[:, H:H + KV], cos, sin)
        v = x[:, H + KV:]
        o = self.sdpa(q, k, v, attn_mask=mask)                                         # [1, H, L, D]
        h = h + self.o(o.transpose(1, 2).reshape(1, L, H * D))
        g, u = self.gate_up(self.n2(h, self.w2)).split(self.inter, dim=-1)
        return h + self.down(F.silu(g) * u)


class FastGraniteLM(nn.Module):
    """The shared editor weights (window-independent)."""

    def __init__(self, asr_model: nn.Module):
        super().__init__()
        from coreai_torch.composite_ops import RMSNormImpl

        lm = asr_model.language_model
        tc = asr_model.config.text_config
        self.embed = lm.model.embed_tokens
        self.layers = nn.ModuleList([_LLMLayer(l, float(tc.residual_multiplier)) for l in lm.model.layers])
        self.norm = RMSNormImpl(eps=lm.model.norm.variance_epsilon)
        self.wn = nn.Parameter(lm.model.norm.weight.detach().clone(), requires_grad=False)
        self.lm_head = nn.Linear(self.embed.weight.shape[1], self.embed.weight.shape[0], bias=False)
        self.lm_head.weight.data.copy_(lm.lm_head.weight.detach())
        self.emb_mult = float(tc.embedding_multiplier)
        self.head_dim = self.layers[0].D
        self.register_buffer("inv_freq", lm.model.rotary_emb.inv_freq.detach().float().clone())


class FastGraniteEditForCoreAI(nn.Module):
    """One bidirectional pass for a fixed (A, U); `lm` is shared by every function."""

    def __init__(self, lm: FastGraniteLM, audio_len: int, text_len: int, dt=DT):
        super().__init__()
        self.lm = lm
        self.audio_len, self.text_len = audio_len, text_len
        L = audio_len + text_len
        freqs = torch.arange(L, dtype=torch.float32)[:, None] * lm.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos().view(1, 1, L, -1).to(dt))
        self.register_buffer("sin", emb.sin().view(1, 1, L, -1).to(dt))

    def forward(self, audio_embeds, text_ids, attn_mask):
        lm = self.lm
        L = self.audio_len + self.text_len
        dt = self.cos.dtype
        h = torch.cat([audio_embeds.to(dt), lm.embed(text_ids).to(dt)], dim=1) * lm.emb_mult
        mask = (attn_mask > 0.5).view(1, 1, 1, L)          # the composite SDPA takes a BOOL mask (True = attend)
        for layer in lm.layers:
            h = layer(h, self.cos, self.sin, mask)
        h = lm.norm(h[:, self.audio_len:], lm.wn)
        return torch.argmax(lm.lm_head(h), dim=-1).to(torch.int32)


def externalize_specs():
    from coreai_torch.composite_ops import SDPA, RMSNormImpl
    from coreai_torch.externalize import ExternalizeSpec

    return [ExternalizeSpec(target_class=RMSNormImpl, composite_op_name="rms_norm", composite_attrs=["axes", "eps"]),
            ExternalizeSpec(target_class=SDPA, composite_op_name="scaled_dot_product_attention",
                            composite_attrs=["scale", "is_causal", "window_size"])]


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
