"""Fast encoder graph for Cohere Transcribe 2: `encode_<F>` / `encode_ts_<F>`
built from Core AI composite ops and fused weights.

Same contract and math as `Cohere2EncoderForCoreAI` (models.py), with fewer,
larger kernels — the Core AI GPU path pays CPU encoding cost per op, so the op
count matters as much as the FLOPs:

  * every RMSNorm is a composite `rms_norm` (`RMSNormImpl`, fp32 accumulation
    inside); the per-head q/k norms of an encoder block are ONE composite over
    [1, 2H, T, D] with a (2H, 1, D) weight;
  * self-attention is `F.scaled_dot_product_attention` (kept by the decomp
    table and lowered to the composite `scaled_dot_product_attention`);
  * q/k/v are one Linear, gate/up of each SwiGLU one Linear (the macaron 0.5
    folded into down_proj), the conv module's pointwise convs are Linears
    (no layout transposes), its BatchNorm is folded into the depthwise conv;
  * every decoder layer's cross-attention K and V projections are one Linear,
    their k_norms one composite over [1, T, L*H, D] (per-layer weights
    broadcast in a second multiply).

The block outputs feeding the alignment heads are returned explicitly
(`taps`), so `encode_ts_<F>` needs no monkey-patching of the norm calls.

Fused weights are built once (`Cohere2FastEncoderCore`) and shared by every
window's wrapper (`Cohere2FastEncodeFn`), so the converter stores them once.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .models import KV_CACHE_DTYPE, MASK_NEG, PRESCALE_ATTR, _rope_tables, enc_frames


def _cat_linear(linears: list[nn.Module], scale: float = 1.0) -> nn.Linear:
    """One Linear computing every `linears` output, concatenated (weights scaled by `scale`)."""
    w = torch.cat([l.weight.detach().reshape(l.weight.shape[0], -1) for l in linears], 0) * scale
    has_b = any(getattr(l, "bias", None) is not None for l in linears)
    out = nn.Linear(w.shape[1], w.shape[0], bias=has_b)
    out.weight.data.copy_(w)
    if has_b:
        out.bias.data.copy_(torch.cat([
            (l.bias.detach() if l.bias is not None else torch.zeros(l.weight.shape[0])) for l in linears]) * scale)
    return out


def _fold_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> nn.Conv1d:
    s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
    out = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size[0], padding=conv.padding[0],
                    groups=conv.groups, bias=True)
    out.weight.data.copy_(conv.weight.detach() * s.view(-1, 1, 1))
    b = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels)
    out.bias.data.copy_((b - bn.running_mean) * s + bn.bias.detach())
    return out


def _prescale(norm: nn.Module) -> float:
    return float(getattr(norm, PRESCALE_ATTR, 1.0))


class _Norm(nn.Module):
    """Composite RMSNorm with the calibrated fp16 pre-scale (see models.rms_norm)."""

    def __init__(self, weight: torch.Tensor, eps: float, prescale: float = 1.0):
        super().__init__()
        from coreai_torch.composite_ops import RMSNormImpl

        self.s = prescale
        self.impl = RMSNormImpl(eps=eps / (prescale * prescale))
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)

    def forward(self, x):
        if self.s != 1.0:
            x = x * (1.0 / self.s)
        return self.impl(x, self.weight)


class _Block(nn.Module):
    def __init__(self, blk: nn.Module, heads: int, eps: float):
        super().__init__()
        a, c = blk.self_attn, blk.conv
        self.H = heads
        self.D = a.q_proj.out_features // heads
        self.n_ff1 = _Norm(blk.norm_feed_forward1.weight, eps, _prescale(blk.norm_feed_forward1))
        self.n_att = _Norm(blk.norm_self_att.weight, eps, _prescale(blk.norm_self_att))
        self.n_conv = _Norm(blk.norm_conv.weight, eps, _prescale(blk.norm_conv))
        self.n_ff2 = _Norm(blk.norm_feed_forward2.weight, eps, _prescale(blk.norm_feed_forward2))
        f1, f2 = blk.feed_forward1, blk.feed_forward2
        self.ff1_in = _cat_linear([f1.gate_proj, f1.up_proj])
        self.ff1_out = _cat_linear([f1.down_proj], 0.5)
        self.ff2_in = _cat_linear([f2.gate_proj, f2.up_proj])
        self.ff2_out = _cat_linear([f2.down_proj], 0.5)
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.o = _cat_linear([a.o_proj])
        # q and k per-head norms as one composite over [1, 2H, T, D]
        sq, sk = _prescale(a.q_norm), _prescale(a.k_norm)
        s = max(sq, sk)
        w = torch.cat([a.q_norm.weight.detach().view(1, -1).expand(heads, -1),
                       a.k_norm.weight.detach().view(1, -1).expand(heads, -1)], 0).reshape(2 * heads, 1, self.D)
        self.qk_norm = _Norm(w, eps, s)
        self.pw1 = _cat_linear([c.pointwise_conv1])
        self.dw = _fold_bn(c.depthwise_conv, c.norm)
        self.pw2 = _cat_linear([c.pointwise_conv2])
        self.ff = self.ff1_in.out_features // 2

    def forward(self, h, valid_t, keymask, cos, sin_signed):
        T, H, D = h.shape[1], self.H, self.D
        # FF1 (macaron half step, 0.5 folded into ff1_out)
        g, u = self.ff1_in(self.n_ff1(h)).split(self.ff, dim=-1)
        h = h + self.ff1_out(F.silu(g) * u)
        # self-attention
        x = self.qkv(self.n_att(h)).view(1, T, 3 * H, D).transpose(1, 2)     # [1,3H,T,D]
        qk = self.qk_norm(x[:, :2 * H])
        half = D // 2
        qk = qk * cos + torch.cat([qk[..., half:], qk[..., :half]], dim=-1) * sin_signed
        o = F.scaled_dot_product_attention(qk[:, :H], qk[:, H:], x[:, 2 * H:], attn_mask=keymask,
                                           scale=D ** -0.5)
        h = h + self.o(o.transpose(1, 2).reshape(1, T, H * D))
        # conv module
        a, b = self.pw1(self.n_conv(h)).split(h.shape[-1], dim=-1)
        y = a * torch.sigmoid(b)
        y = torch.where(valid_t, y, torch.zeros_like(y))                     # [1,T,C]
        y = F.silu(self.dw(y.transpose(1, 2))).transpose(1, 2)
        h = h + self.pw2(y)
        # FF2
        g, u = self.ff2_in(self.n_ff2(h)).split(self.ff, dim=-1)
        return h + self.ff2_out(F.silu(g) * u)


class Cohere2FastEncoderCore(nn.Module):
    """Window-independent fused weights (shared by every `encode_*` function)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        inner = model.model
        enc = inner.encoder
        ecfg, dcfg = model.config.encoder_config, model.config.decoder_config
        eps = ecfg.rms_norm_eps
        self.sub = copy.deepcopy(enc.subsampler)   # convs + linear, unchanged math (own copy: .half() below)
        self.blocks = nn.ModuleList([_Block(b, ecfg.num_attention_heads, eps) for b in enc.layers])
        self.out_norm = _Norm(enc.out_norm.weight, eps, _prescale(enc.out_norm))
        self.projector = _cat_linear([inner.multi_modal_projector.linear])
        cross = [layer.encoder_attn for layer in inner.decoder.layers]
        self.L = len(cross)
        self.dH = dcfg.num_attention_heads
        self.dD = dcfg.head_dim
        # [K_0 .. K_{L-1} | V_0 .. V_{L-1}]
        self.cross_kv = _cat_linear([ca.k_proj for ca in cross] + [ca.v_proj for ca in cross])
        ks = [_prescale(ca.k_norm) for ca in cross]
        s = max(ks)
        self.k_norm = _Norm(torch.ones(self.dD), cross[0].k_norm.variance_epsilon, s)
        self.k_norm_w = nn.Parameter(torch.stack([ca.k_norm.weight.detach() for ca in cross])
                                     .view(1, 1, self.L, 1, self.dD).expand(1, 1, self.L, self.dH, self.dD)
                                     .reshape(1, 1, self.L * self.dH, self.dD).clone(), requires_grad=False)
        self.n_mels = ecfg.num_mel_bins
        self.e_hd = ecfg.hidden_size // ecfg.num_attention_heads
        self.rope_theta = ecfg.rope_parameters["rope_theta"]
        self.factor = ecfg.subsampling_factor


class Cohere2FastEncodeFn(nn.Module):
    """One window of the fast encoder: (mel [1,128,F] f32, length [1] i32)
    -> (cross_k, cross_v [L, H, t_max, D] f16[, block taps...]).

    `taps`: encoder block indices whose outputs [1, T, hidden] are returned
    after cross_k / cross_v, in the given order — the alignment heads' inputs
    (`tap_dtype`: fp32 for an in-graph head, fp16 as function outputs)."""

    def __init__(self, core: Cohere2FastEncoderCore, frames: int, t_max: int, taps: tuple[int, ...] = (),
                 tap_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.core = core
        self.frames = frames
        self.n_mels = core.n_mels
        self.T = enc_frames(frames, core.factor)
        self.t_max = t_max
        self.taps = tuple(taps)
        self.tap_dtype = tap_dtype
        assert self.T <= t_max
        cos, sin = _rope_tables(core.rope_theta, core.e_hd, self.T)
        half = core.e_hd // 2
        sin_signed = torch.cat([-sin[:, :half], sin[:, half:]], dim=-1)
        dt = core.out_norm.weight.dtype
        self.register_buffer("rope_cos", cos.to(dt))
        self.register_buffer("rope_sin", sin_signed.to(dt))
        sizes = [frames]
        for _ in range(3):
            sizes.append((sizes[-1] - 1) // 2 + 1)
        for i, n in enumerate(sizes):
            self.register_buffer(f"ar{i}", torch.arange(n, dtype=torch.int32))

    def _subsample(self, mel, length):
        sub = self.core.sub
        x = mel.transpose(1, 2)                                       # [1,F,128]
        x = torch.where((self.ar0 < length.reshape(1)).view(1, -1, 1), x, torch.zeros_like(x))
        h = x.unsqueeze(1)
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
        return sub.linear(h), cur

    def forward(self, mel: torch.Tensor, length: torch.Tensor):
        core = self.core
        dt = core.out_norm.weight.dtype
        h, enc_len = self._subsample(mel.to(dt), length)
        valid = self.ar3 < enc_len                                    # [T]
        valid_t = valid.view(1, -1, 1)
        keymask = valid.view(1, 1, 1, self.T)                         # bool: True = attend
        tapped = {}
        for i, blk in enumerate(core.blocks):
            h = blk(h, valid_t, keymask, self.rope_cos, self.rope_sin)
            if i in self.taps:
                tapped[i] = h
        e = core.projector(core.out_norm(h))                          # [1,T,1024]
        L, H, D, T = core.L, core.dH, core.dD, self.T
        kv = core.cross_kv(e).view(1, T, 2 * L * H, D)
        k = core.k_norm(kv[:, :, :L * H]) * core.k_norm_w             # [1,T,LH,D]
        v = kv[:, :, L * H:]
        ck = k.view(T, L, H, D).permute(1, 2, 0, 3)                   # [L,H,T,D]
        cv = v.reshape(T, L, H, D).permute(1, 2, 0, 3)
        if self.t_max > T:
            pad = torch.zeros(L, H, self.t_max - T, D, dtype=ck.dtype)
            ck = torch.cat([ck, pad], dim=2)
            cv = torch.cat([cv, pad], dim=2)
        outs = (ck.to(KV_CACHE_DTYPE), cv.to(KV_CACHE_DTYPE))
        return outs + tuple(tapped[i].to(self.tap_dtype) for i in self.taps)


def build_core(model: nn.Module, dtype: str = "float16") -> Cohere2FastEncoderCore:
    """Fused fast-encoder weights from a (prescale-calibrated) fp32 HF model."""
    core = Cohere2FastEncoderCore(model).eval()
    if dtype == "float16":
        core = core.half()
    return core


def externalize_specs():
    from coreai_torch.composite_ops import RMSNormImpl
    from coreai_torch.externalize import ExternalizeSpec

    return [ExternalizeSpec(target_class=RMSNormImpl, composite_op_name="rms_norm",
                            composite_attrs=["axes", "eps"])]


def add_encode(converter, wrapper: Cohere2FastEncodeFn, name: str, output_names: list[str],
               extra=None) -> None:
    """Stage one window (`extra`: optional head module applied to the outputs —
    see alignment.Cohere2FastEncodeTSFn)."""
    import coreai_torch

    module = extra if extra is not None else wrapper
    mel = torch.zeros(1, wrapper.n_mels, wrapper.frames, dtype=torch.float32)
    length = torch.tensor([wrapper.frames], dtype=torch.int32)
    converter.add_pytorch_module(
        module,
        export_fn=lambda m: torch.export.export(m, args=(mel, length)).run_decompositions(
            coreai_torch.get_decomp_table()),
        externalize_modules=externalize_specs(),
        input_names=["mel", "length"], output_names=output_names, entrypoint_name=name)


def quantize_int8(fn: Cohere2FastEncodeFn, block_size: int | None = None) -> None:
    """int8 per-channel symmetric weights (coreai_opt `w8`, eager) for every
    Linear / Conv1d of the shared core, in place; the subsampler's Conv2d and
    the norms stay fp16. Unlike fp16 weights — which Core AI specializes into
    every function separately (a 2B asset with 3 windows held ~11 GB of
    specialized weights) — int8 weights stay shared across functions."""
    from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig

    if block_size:
        from coreai_opt.quantization import ModuleQuantizerConfig
        from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

        spec = QuantizationSpec(dtype=torch.int8, qscheme=QuantizationScheme.SYMMETRIC,
                                granularity=PerBlockGranularity(axis=None, block_size=block_size))
        cfg = QuantizerConfig(global_config=ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None,
                                                                  op_state_spec={"weight": spec}),
                              execution_mode=ExecutionMode.EAGER)
    else:
        cfg = QuantizerConfig.presets.w8(execution_mode=ExecutionMode.EAGER)
    for n, m in fn.named_modules():
        if n and not isinstance(m, (nn.Linear, nn.Conv1d)) and not list(m.children()):
            cfg.set_module_name(n, None)
        if isinstance(m, (_Norm, nn.Conv2d)):
            cfg.set_module_name(n, None)
    q = Quantizer(fn, cfg)
    q.prepare((torch.zeros(1, fn.n_mels, fn.frames), torch.tensor([fn.frames], dtype=torch.int32)))
    q.finalize()
