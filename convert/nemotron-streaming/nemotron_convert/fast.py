"""v2 encoder graph for the cache-aware Nemotron encoders (`--graph v2`).

Same math as NeMo's `ConformerEncoder.forward_for_export` with the streaming
caches, re-expressed the way the Parakeet v2 encoder is (convert/parakeet-tdt):

* attention: one fused q/k/v Linear over [cache | chunk] and the SDPA
  composite (`F.scaled_dot_product_attention`) with the Transformer-XL
  position term (rel-shifted) plus the chunked-limited / cache-validity mask
  as its additive mask. `linear_pos(pos_emb)` is precomputed once for the
  largest window and sliced per window (computed in-graph it makes the first
  specialization explode, see COREAI-SPEED-PLAYBOOK.md Parakeet findings).
* convolution module: the two pointwise convs as Linears (int8-quantizable; an
  int8 Conv1d fails to specialize on the GPU), the causal depthwise conv fed
  [cache_last_time | chunk] with no padding, LayerNorm kept (this checkpoint
  uses `conv_norm_type: layer_norm`, nothing to fold).
* fp16 activations and weights inside; the three streaming caches stay fp32
  at the function boundary (the Swift EncoderSession allocates fp32 states)
  and are cast in and out.

Chunking contract (the fix for the dropped words, see README "Streaming
chunks"): every encode function takes `9 + 8*(r+1)*k` mel frames — the last 9
mel frames of the previous chunk (NeMo's pre-encode cache; zeros for the first
chunk) followed by k sub-chunks of the att-context tier [left, r]. NeMo drops
the 2 subsampled frames that belong to the pre-encode cache and returns
`(r+1)*k` frames. One call with k sub-chunks equals k streaming steps (max
|diff| 1e-5 in fp32, measured), so the batch path uses big k and the live path
k = 1.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class FastCachedConv(nn.Module):
    """Drop-in for NeMo's ConformerConvolution in cache-aware streaming (eval)."""

    def __init__(self, conv: nn.Module) -> None:
        super().__init__()
        assert conv.norm_type == "layer_norm", conv.norm_type
        pw1, pw2, dw = conv.pointwise_conv1, conv.pointwise_conv2, conv.depthwise_conv
        assert dw._right_padding == 0, "causal depthwise conv expected"
        self.lin1 = nn.Linear(pw1.in_channels, pw1.out_channels, bias=pw1.bias is not None)
        self.lin1.weight.data.copy_(pw1.weight.detach()[:, :, 0])
        if pw1.bias is not None:
            self.lin1.bias.data.copy_(pw1.bias.detach())
        self.lin2 = nn.Linear(pw2.in_channels, pw2.out_channels, bias=pw2.bias is not None)
        self.lin2.weight.data.copy_(pw2.weight.detach()[:, :, 0])
        if pw2.bias is not None:
            self.lin2.bias.data.copy_(pw2.bias.detach())
        self.dw = nn.Conv1d(dw.in_channels, dw.out_channels, dw.kernel_size[0], padding=0,
                            groups=dw.groups, bias=dw.bias is not None)
        self.dw.weight.data.copy_(dw.weight.detach())
        if dw.bias is not None:
            self.dw.bias.data.copy_(dw.bias.detach())
        self.norm = conv.batch_norm            # NeMo keeps the LayerNorm under this name
        self.act = conv.activation

    def forward(self, x, pad_mask=None, cache=None):        # x [B, T, C], cache [B, C, 8]
        x = nn.functional.glu(self.lin1(x), dim=-1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        xt = torch.cat([cache, x.transpose(1, 2)], dim=-1)  # [B, C, 8 + T]
        next_cache = xt[:, :, -cache.size(-1):]
        y = self.dw(xt).transpose(1, 2)                       # [B, T, C]
        y = self.act(self.norm(y))
        return self.lin2(y), next_cache


class FastCachedRelPosAttention(nn.Module):
    """Drop-in for NeMo's RelPositionMultiHeadAttention with a cache (eval)."""

    def __init__(self, att: nn.Module, p_full: torch.Tensor) -> None:
        super().__init__()
        self.h, self.d_k = att.h, att.d_k
        d = self.h * self.d_k
        w = torch.cat([att.linear_q.weight, att.linear_k.weight, att.linear_v.weight]).detach()
        self.qkv = nn.Linear(d, 3 * d, bias=att.linear_q.bias is not None)
        self.qkv.weight.data.copy_(w)
        if att.linear_q.bias is not None:
            self.qkv.bias.data.copy_(torch.cat([att.linear_q.bias, att.linear_k.bias,
                                                att.linear_v.bias]).detach())
        self.linear_out = att.linear_out
        self.register_buffer("bias_u", att.pos_bias_u.detach().clone().view(1, self.h, 1, self.d_k))
        self.register_buffer("bias_v", att.pos_bias_v.detach().clone().view(1, self.h, 1, self.d_k))
        with torch.no_grad():
            p = att.linear_pos(p_full).view(1, -1, self.h, self.d_k).transpose(1, 2).contiguous()
        self.register_buffer("p_full", p)                     # [1, H, 2*Lmax-1, D]
        self.l_max = (p.shape[2] + 1) // 2

    def forward(self, query, key=None, value=None, mask=None, pos_emb=None, cache=None):
        B, T, _ = query.shape
        H, D = self.h, self.d_k
        kv_in = torch.cat([cache, query], dim=1)              # [B, C + T, d]
        L = kv_in.shape[1]
        next_cache = kv_in[:, T:]                             # NeMo update_cache (cache_drop_size 0)
        qkv = self.qkv(kv_in)                                 # q rows only matter for the last T
        q = qkv[:, L - T:, :H * D].reshape(B, T, H, D).transpose(1, 2)
        k = qkv[:, :, H * D:2 * H * D].reshape(B, L, H, D).transpose(1, 2)
        v = qkv[:, :, 2 * H * D:].reshape(B, L, H, D).transpose(1, 2)
        p = self.p_full[:, :, self.l_max - L:self.l_max + L - 1]   # [1, H, 2L-1, D]
        bd = torch.matmul(q + self.bias_v, p.transpose(-2, -1))   # [B, H, T, 2L-1]
        # NeMo rel_shift, then keep the first L (key) columns
        bd = nn.functional.pad(bd, (1, 0)).view(B, H, -1, T)[:, :, 1:].reshape(B, H, T, 2 * L - 1)[..., :L]
        scale = D ** -0.5
        mbias = bd * scale
        if mask is not None:                                  # NeMo: True = masked
            mbias = mbias.masked_fill(mask.unsqueeze(1), -10000.0)
        o = nn.functional.scaled_dot_product_attention(q + self.bias_u, k, v, attn_mask=mbias, scale=scale)
        return self.linear_out(o.transpose(1, 2).reshape(B, T, H * D)), next_cache


def use_fast_graph(encoder: nn.Module, max_mel_frames: int) -> int:
    """Swap every layer's attention / conv module for the fast cached versions
    (in place). `max_mel_frames` is the largest encode window (incl. the 9
    pre-encode frames); the position table is sized for it plus the cache."""
    t = max_mel_frames
    for _ in range(int(math.log2(encoder.subsampling_factor))):
        t = t // 2 + 1                                        # causal k3/s2 convs: floor(L/2)+1
    l_max = t + int(encoder.att_context_size[0])
    encoder.pos_enc.extend_pe(l_max, encoder.pos_enc.pe.device, encoder.pos_enc.pe.dtype)
    pe = encoder.pos_enc.pe
    c = pe.size(1) // 2 + 1
    p_full = pe[:, c - l_max:c + l_max - 1]
    n = 0
    for layer in encoder.layers:
        layer.conv = FastCachedConv(layer.conv).eval()
        layer.self_attn = FastCachedRelPosAttention(layer.self_attn, p_full).eval()
        n += 1
    return n


def subsampled_len(mel_frames: int, factor: int = 8) -> int:
    """NeMo's causal ConvSubsampling length: floor(L/2)+1 per stride-2 stage."""
    t = mel_frames
    for _ in range(int(math.log2(factor))):
        t = t // 2 + 1
    return t


PRE_ENCODE_FRAMES = 9          # NeMo streaming_cfg.pre_encode_cache_size[1] for these checkpoints


class NemotronEncoderV2(nn.Module):
    """fp16 cache-aware encoder (fast layers) with fp32 caches at the boundary."""

    def __init__(self, encoder: nn.Module, prompt_kernel: nn.Module | None, num_prompts: int,
                 left_ctx: int, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.inner = encoder.to(dtype)
        self.prompt_kernel = prompt_kernel.to(dtype) if prompt_kernel is not None else None
        self.num_prompts = num_prompts
        self.dtype = dtype
        n_layers, d = len(encoder.layers), encoder.d_model
        conv_ctx = encoder.layers[0].conv.dw.kernel_size[0] - 1
        self.register_buffer("cache_last_channel", torch.zeros(1, n_layers, left_ctx, d))
        self.register_buffer("cache_last_time", torch.zeros(1, n_layers, d, conv_ctx))
        self.register_buffer("cache_last_channel_len", torch.zeros(1, dtype=torch.int64))

    def forward(self, mel_chunk, mel_length, lang_id=None):
        dt = self.dtype
        enc, _len, lc, lt, ll = self.inner.forward_for_export(
            mel_chunk.to(dt), mel_length,
            self.cache_last_channel.to(dt), self.cache_last_time.to(dt), self.cache_last_channel_len)
        self.cache_last_channel.copy_(lc.float())
        self.cache_last_time.copy_(lt.float())
        self.cache_last_channel_len.copy_(ll)
        enc = enc.transpose(1, 2)
        if self.prompt_kernel is not None:
            prompt = lang_id.reshape(1, 1, self.num_prompts).to(dt).expand(
                enc.shape[0], enc.shape[1], self.num_prompts)
            enc = self.prompt_kernel(torch.cat([enc, prompt], dim=-1))
        return enc.float().contiguous()


def int8_b32(wrapper: nn.Module, example_inputs, skip=("prompt_kernel",)):
    """int8 weights, one scale per 32 input channels, on every encoder Linear
    (the Parakeet / Cohere 2 v2 recipe). Convs keep fp16 weights."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    spec = QuantizationSpec(dtype=torch.int8, qscheme=QuantizationScheme.SYMMETRIC,
                            granularity=PerBlockGranularity(axis=None, block_size=32))
    cfg = QuantizerConfig(
        global_config=ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None,
                                            op_state_spec={"weight": spec}),
        execution_mode=ExecutionMode.EAGER)
    n_q = 0
    for n, m in wrapper.named_modules():
        if not n or list(m.children()):
            continue
        if isinstance(m, nn.Linear) and not any(s in n for s in skip):
            n_q += 1
        else:
            cfg.set_module_name(n, None)
    q = Quantizer(wrapper, cfg)
    q.prepare(example_inputs=example_inputs)
    out = q.finalize()
    print(f"int8-b32: {n_q} Linears")
    return out if out is not None else wrapper
