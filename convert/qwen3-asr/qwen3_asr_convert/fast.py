"""Qwen3-ASR v2 graphs (`--graph v2`): an exact, GPU-friendly audio encoder and the
whole greedy decode as ONE in-graph while loop.

  encode_<W>   : (mel [1, 128, W] f32, mel_length [1] i32) -> audio_embeds [1, S, hidden] f16
                 S = (W // 100) * 13; rows >= audio_tokens(mel_length) are padding.
  decode_q3_<W>: (audio_embeds [1, S, hidden] f16, rows [1] i32) -> seq [N] i32, n [1] i32
                 the prompt [pre ids ; first `rows` audio rows ; post ids] spliced in-graph,
                 prefilled in one pass, then decoded greedily by a torch `while_loop`
                 (-> `coreai.while_`) until an end token, N tokens, or a sustained
                 period-1..3 repetition over the last 32 tokens (the engine's guard).

Encoder = upstream `Qwen3ASRAudioEncoder` (transformers backend) for one fixed
window, exactly (max |diff| ~3e-6 in fp32 vs the real tower on 10 s / 25.7 s clips):
  - mel frames >= mel_length are ZERO (upstream zero-pads only the tail chunk and
    drops the chunks past it);
  - each 100-frame chunk goes through the conv stack on its own and gets the
    sinusoid positions 0..12 (positions restart per chunk);
  - attention runs over ALL real tokens (the transformers backend ignores
    cu_seqlens under sdpa/eager), padding keys masked.
The 0.x graph (models.Qwen3ASRAudioEncoderForCoreAI) used global positions 0..S-1,
104-token block-local attention and spliced all S rows (20 s of padding for a
10 s clip) -- three departures from upstream.
GPU recipe: fp16 activations (no layer exceeds |x| ~ 45 on the clips probed), q/k/v
fused, SDPA, int8-b32 weights on every Linear; the 3x3 convs stay fp16.

Decoder (28-layer Qwen3, GQA 16/8, q/k RMSNorm, RoPE theta 1e6): fp16 activations,
RMSNorm with fp32 accumulation, q/k/v and gate/up fused, the q and k heads normalized and
rotated as one block, RoPE computed in-graph from the position (cos/sin of pos * inv_freq).
The prompt's K/V are computed once and closed over by the loop; the loop carries only the
generated rows [L, KV, N, D] f16, and a step attends over [prompt | generated | own row]
with one softmax over the concatenated scores (no cache concat: a loop-carried cache is
copied whenever it is rewritten, so carrying fewer rows and never concatenating caches is
what keeps a step cheap). int8-b32 Linears (quantized on a loop-free probe that shares them). The tied
embedding table is stored int8 with one fp16 scale per 32 columns (gathered rows
are dequantized), lm_head is its own int8-b32 Linear.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DT = torch.float16
REPEAT_WINDOW = 32
CHUNK = 100          # mel frames per conv chunk
TOK_PER_CHUNK = 13


def audio_tokens(n):
    """Upstream _get_feat_extract_output_lengths (works on ints and int tensors)."""
    if isinstance(n, int):
        rem = n % CHUNK
        a = rem
        for _ in range(3):
            a = (a - 1) // 2 + 1
        return (n // CHUNK) * TOK_PER_CHUNK + a

    def fdiv(x, d):
        return torch.div(x, d, rounding_mode="floor")
    full = fdiv(n, CHUNK)
    a = n - full * CHUNK
    for _ in range(3):
        a = fdiv(a - 1, 2) + 1
    return full * TOK_PER_CHUNK + a


def _cat_linear(linears: list[nn.Linear]) -> nn.Linear:
    w = torch.cat([l.weight.detach() for l in linears], 0)
    bias = any(l.bias is not None for l in linears)
    out = nn.Linear(w.shape[1], w.shape[0], bias=bias)
    out.weight.data.copy_(w)
    if bias:
        out.bias.data.copy_(torch.cat([
            l.bias.detach() if l.bias is not None else torch.zeros(l.weight.shape[0]) for l in linears]))
    return out


# ---------------------------------------------------------------- encoder


class _EncLayer(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        a = layer.self_attn
        self.H = a.num_heads
        self.D = a.q_proj.out_features // self.H
        self.scale = float(a.scaling)
        self.ln1, self.ln2 = layer.self_attn_layer_norm, layer.final_layer_norm
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.out = a.out_proj
        self.fc1, self.fc2 = layer.fc1, layer.fc2
        self.act = layer.activation_fn

    def forward(self, x, mask):
        S = x.shape[1]
        H, D = self.H, self.D
        q = self.qkv(self.ln1(x)).view(1, S, 3 * H, D).transpose(1, 2)
        o = F.scaled_dot_product_attention(q[:, :H], q[:, H:2 * H], q[:, 2 * H:], attn_mask=mask, scale=self.scale)
        x = x + self.out(o.transpose(1, 2).reshape(1, S, H * D))
        return x + self.fc2(self.act(self.fc1(self.ln2(x))))


class FastQ3Encoder(nn.Module):
    """Window-independent weights of the audio tower."""

    def __init__(self, tower: nn.Module):
        super().__init__()
        t = tower
        self.conv1, self.conv2, self.conv3 = t.conv2d1, t.conv2d2, t.conv2d3
        self.conv_out = t.conv_out
        self.register_buffer("pos", t.positional_embedding.positional_embedding[:TOK_PER_CHUNK].detach().clone())
        self.layers = nn.ModuleList([_EncLayer(l) for l in t.layers])
        self.ln_post, self.proj1, self.proj2, self.act = t.ln_post, t.proj1, t.proj2, t.act
        self.n_mels = t.config.num_mel_bins


class FastQ3EncodeForCoreAI(nn.Module):
    def __init__(self, enc: FastQ3Encoder, frames: int):
        super().__init__()
        assert frames % CHUNK == 0
        self.enc, self.W = enc, frames
        self.nc = frames // CHUNK
        self.S = self.nc * TOK_PER_CHUNK
        self.register_buffer("frame_idx", torch.arange(frames, dtype=torch.int32))
        self.register_buffer("tok_idx", torch.arange(self.S, dtype=torch.int32))

    def forward(self, mel, mel_length):
        e = self.enc
        n = mel_length.view(1)
        x = torch.where((self.frame_idx < n).view(1, 1, self.W), mel, torch.zeros_like(mel)).to(DT)
        x = x.view(1, e.n_mels, self.nc, CHUNK).permute(2, 0, 1, 3).reshape(self.nc, 1, e.n_mels, CHUNK)
        x = F.gelu(e.conv1(x))
        x = F.gelu(e.conv2(x))
        x = F.gelu(e.conv3(x))
        b, c, f, t = x.shape
        x = e.conv_out(x.permute(0, 3, 1, 2).reshape(b, t, c * f)) + e.pos.to(DT)               # [nc, 13, d]
        x = x.reshape(1, self.S, -1)
        mask = (self.tok_idx < audio_tokens(n)).view(1, 1, 1, self.S)                           # bool: True = attend
        for layer in e.layers:
            x = layer(x, mask)
        return e.proj2(e.act(e.proj1(e.ln_post(x))))


# ---------------------------------------------------------------- decoder


def _rms(x, w, eps):
    v = x.float()
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    return (v * w).to(x.dtype)


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * sin


class _Q3Layer(nn.Module):
    def __init__(self, layer: nn.Module, eps: float):
        super().__init__()
        a, m = layer.self_attn, layer.mlp
        self.D = a.head_dim
        self.H = a.q_proj.out_features // self.D
        self.KV = a.k_proj.out_features // self.D
        self.scale = float(a.scaling)
        self.eps = eps
        self.register_buffer("w1", layer.input_layernorm.weight.detach().float().clone())
        self.register_buffer("w2", layer.post_attention_layernorm.weight.detach().float().clone())
        # q and k heads are RMS-normalized (per head, over D) and rotated as ONE [H+KV] block
        wq, wk = a.q_norm.weight.detach().float(), a.k_norm.weight.detach().float()
        self.register_buffer("wqk", torch.cat([wq.expand(self.H, self.D), wk.expand(self.KV, self.D)]).clone())
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.o = a.o_proj
        self.gate_up = _cat_linear([m.gate_proj, m.up_proj])
        self.down = m.down_proj
        self.inter = m.gate_proj.out_features

    def mlp(self, h):
        g, u = self.gate_up(_rms(h, self.w2, self.eps)).split(self.inter, dim=-1)
        return h + self.down(F.silu(g) * u)

    def _qkv(self, h, T, cos, sin):
        H, KV, D = self.H, self.KV, self.D
        x = self.qkv(_rms(h, self.w1, self.eps)).view(1, T, H + 2 * KV, D)
        qk = _rope(_rms(x[:, :, :H + KV], self.wqk, self.eps).transpose(1, 2), cos, sin)
        return qk[:, :H], qk[:, H:], x[:, :, H + KV:].transpose(1, 2)                    # [1, *, T, D]

    def prefill(self, h, cos, sin, mask):
        T = h.shape[1]
        H, KV, D = self.H, self.KV, self.D
        q, k, v = self._qkv(h, T, cos, sin)
        G = H // KV
        kr = k.unsqueeze(2).expand(1, KV, G, T, D).reshape(1, H, T, D)
        vr = v.unsqueeze(2).expand(1, KV, G, T, D).reshape(1, H, T, D)
        o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask, scale=self.scale)
        h = h + self.o(o.transpose(1, 2).reshape(1, T, H * D))
        return self.mlp(h), k, v

    def step(self, h, cos, sin, kp, vp, kg, vg, bias):
        """One token. h [1, d]; kp/vp [1, KV, B, D] the prompt rows (fixed for the pass);
        kg/vg [1, KV, N, D] the generated rows; bias [1, 1, 1, B+N] additive (0 / -30000).
        Attends over [prompt | generated | own row] with one softmax over the concatenated
        scores, so no cache is concatenated or copied. -> (h, k, v [1, KV, 1, D])."""
        H, KV, D = self.H, self.KV, self.D
        G = H // KV
        q, k, v = self._qkv(h.view(1, 1, -1), 1, cos, sin)
        q = q.reshape(1, KV, G, D) * self.scale                                             # a group's heads as rows
        s = torch.cat([torch.matmul(q, kp.transpose(-1, -2)), torch.matmul(q, kg.transpose(-1, -2))], dim=-1) + bias
        s = torch.cat([s, (q * k).sum(-1, keepdim=True)], dim=-1)                           # [1, KV, G, B+N+1]
        p = torch.softmax(s.float(), dim=-1).to(q.dtype)
        B, N = kp.shape[2], kg.shape[2]
        o = torch.matmul(p[..., :B], vp) + torch.matmul(p[..., B:B + N], vg) + p[..., B + N:] * v
        h = h + self.o(o.reshape(1, H * D))
        return self.mlp(h), k, v


class FastQ3LM(nn.Module):
    def __init__(self, thinker: nn.Module):
        super().__init__()
        tm = thinker.model
        cfg = tm.config
        self.eps = cfg.rms_norm_eps
        self.layers = nn.ModuleList([_Q3Layer(l, self.eps) for l in tm.layers])
        self.register_buffer("wn", tm.norm.weight.detach().float().clone())
        emb = tm.embed_tokens.weight.detach().float()
        self.lm_head = nn.Linear(emb.shape[1], emb.shape[0], bias=False)
        self.lm_head.weight.data.copy_(emb)
        # the (tied) embedding table as int8 rows with one scale per 32 columns
        blk = emb.view(emb.shape[0], -1, 32)
        sc = blk.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
        self.register_buffer("emb_q", torch.round(blk / sc).to(torch.int8).view_as(emb).clone())
        self.register_buffer("emb_s", sc.squeeze(-1).to(DT).clone())
        self.hidden = emb.shape[1]
        D = self.layers[0].D
        theta = float(cfg.rope_theta)
        self.register_buffer("inv_freq", 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D)))
        self.L, self.KV, self.D = len(self.layers), self.layers[0].KV, D

    def embed(self, ids):
        """ids [n] int64 -> [n, d] (int8 rows x per-32-column scale)."""
        q = self.emb_q.index_select(0, ids).to(DT)
        s = self.emb_s.index_select(0, ids)
        return (q.view(ids.shape[0], -1, 32) * s.unsqueeze(-1)).view(ids.shape[0], self.hidden)

    def rope(self, pos):
        f = pos.to(torch.float32).view(-1, 1) * self.inv_freq.view(1, -1)
        e = torch.cat([f, f], dim=-1)
        return e.cos().to(DT).view(1, 1, -1, self.D), e.sin().to(DT).view(1, 1, -1, self.D)

    def head(self, h):
        return torch.argmax(self.lm_head(_rms(h, self.wn, self.eps)), dim=-1)


class Q3StepProbe(nn.Module):
    """Loop-free decode step through every LLM Linear: what coreai-opt quantizes."""

    def __init__(self, lm: FastQ3LM, m: int = 64):
        super().__init__()
        self.lm, self.m = lm, m

    def forward(self, h):
        lm = self.lm
        cos, sin = lm.rope(torch.zeros(1, dtype=torch.int32, device=h.device))
        kc = torch.zeros(1, lm.KV, self.m, lm.D, dtype=h.dtype, device=h.device)
        bias = torch.zeros(1, 1, 1, 2 * self.m, dtype=h.dtype, device=h.device)
        for layer in lm.layers:
            h, _, _ = layer.step(h, cos, sin, kc, kc, kc, kc, bias)
        return lm.head(h)


class FastQ3DecodeForCoreAI(nn.Module):
    """decode_q3_<W> (see the module docstring). The prompt's K/V rows are computed once
    and closed over by the loop; the loop carries only the generated rows [L, KV, N, D]."""

    def __init__(self, lm: FastQ3LM, audio_rows: int, pre_ids: list[int], post_ids: list[int],
                 max_new: int, eos: list[int]):
        super().__init__()
        self.lm = lm
        self.R, self.Pn, self.Qn = audio_rows, len(pre_ids), len(post_ids)
        self.B = self.Pn + self.R + self.Qn
        self.N = max_new
        self.M = self.B + max_new
        self.eos = list(eos)
        self.register_buffer("pre_ids", torch.tensor(pre_ids, dtype=torch.int64))
        self.register_buffer("post_ids", torch.tensor(post_ids, dtype=torch.int64))
        self.register_buffer("arangeB", torch.arange(self.B, dtype=torch.int32))
        self.register_buffer("arangeN", torch.arange(self.N, dtype=torch.int32))
        self.register_buffer("arangeW", torch.arange(REPEAT_WINDOW, dtype=torch.int32))
        self.register_buffer("causal", torch.ones(self.B, self.B, dtype=torch.bool).tril().view(1, 1, self.B, self.B))

    def _is_eos(self, t):
        r = t == self.eos[0]
        for e in self.eos[1:]:
            r = r | (t == e)
        return r

    def _prefill(self, audio, rows):
        """-> (first token [1] i32, prompt length [1] i32, k, v [L, KV, B, D])."""
        lm = self.lm
        Pn, R, B = self.Pn, self.R, self.B
        src = torch.cat([lm.embed(self.pre_ids), audio[0].to(DT), lm.embed(self.post_ids)], dim=0)
        # [pre ; audio[:rows] ; post ; pad]: positions past pre + rows read R - rows further on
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
        return first, plen.to(torch.int32), torch.cat(ks, 0), torch.cat(vs, 0)

    def forward(self, audio_embeds, rows):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, B, N, W = lm.L, lm.KV, lm.D, self.B, self.N, REPEAT_WINDOW
        arange_n, arange_w = self.arangeN, self.arangeW
        first, plen, kp, vp = self._prefill(audio_embeds, rows)
        bias_p = torch.where(self.arangeB < plen, 0.0, -30000.0).to(DT).view(1, 1, 1, B)    # padding rows

        def cond(n, stop, seq, kg, vg):
            return ((n < N) & (stop == 0)).any()

        def body(n, stop, seq, kg, vg):
            # seq[n-1] is the pending token; it runs at position plen + n - 1 and its
            # K/V become generated row n - 1
            pos = plen + n - 1
            tok = torch.gather(seq, 0, (n - 1).to(torch.int64)).to(torch.int64)
            h = lm.embed(tok)
            cos, sin = lm.rope(pos)
            bias = torch.cat([bias_p, torch.where(arange_n < n - 1, 0.0, -30000.0).to(DT).view(1, 1, 1, N)], -1)
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                h, k, v = layer.step(h, cos, sin, kp[li:li + 1], vp[li:li + 1], kg[li:li + 1], vg[li:li + 1], bias)
                nks.append(k)
                nvs.append(v)
            nxt = lm.head(h).to(torch.int32)
            idx = (n - 1).view(1, 1, 1, 1).expand(L, KV, 1, D).to(torch.int64)
            kg = kg.scatter(2, idx, torch.cat(nks, 0))
            vg = vg.scatter(2, idx, torch.cat(nvs, 0))
            seq = torch.where(arange_n == n, nxt, seq)
            # the engine's repetition guard: the W tokens before the pending one, once n >= W
            win = torch.gather(seq, 0, torch.clamp(arange_w + (n - W), min=0).to(torch.int64))
            rep = ((win[1:] == win[:-1]).all() | (win[2:] == win[:-2]).all() | (win[3:] == win[:-3]).all())
            rep = rep.view(1) & (n >= W)
            return n + 1, (self._is_eos(nxt) | rep).to(torch.int32), seq, kg, vg

        dev = first.device
        seq0 = torch.where(arange_n == 0, first, torch.zeros(N, dtype=torch.int32, device=dev))
        init = (torch.ones(1, dtype=torch.int32, device=dev), self._is_eos(first).to(torch.int32), seq0,
                torch.zeros(L, KV, N, D, dtype=DT, device=dev), torch.zeros(L, KV, N, D, dtype=DT, device=dev))
        n, _, seq, _, _ = while_loop(cond, body, init)
        return seq, n


def decode_example(m: FastQ3DecodeForCoreAI):
    return (torch.zeros(1, m.R, m.lm.hidden, dtype=DT), torch.tensor([m.R], dtype=torch.int32))


def encode_example(m: FastQ3EncodeForCoreAI):
    return (torch.zeros(1, m.enc.n_mels, m.W), torch.tensor([m.W], dtype=torch.int32))


ENCODE_INPUTS, ENCODE_OUTPUTS = ["mel", "mel_length"], ["audio_embeds"]
DECODE_INPUTS, DECODE_OUTPUTS = ["audio_embeds", "rows"], ["seq", "n"]


def quantize_int8_b32(module: nn.Module, example: tuple, block: int = 32, dtype=torch.int8,
                      qscheme: str = "symmetric") -> nn.Module:
    """int8 (or `dtype`=torch.int4/uint4) weights, one scale (and with qscheme "asymmetric" one zero
    point) per `block` input channels, on every Linear."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    spec = QuantizationSpec(dtype=dtype, qscheme=QuantizationScheme(qscheme),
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



def _patch_subbyte_in_loops():
    """coreai-torch 0.4.4 narrows int4 weights to packed 4-bit storage only for
    `constexpr_blockwise_shift_scale` ops in the TOP-LEVEL graph; inside a while_loop body the
    quantized data stays int8 (twice the bytes, and the step reads all of it). After the stock
    pass, narrow every remaining int8 `*.quantized_data` constant whose values all fit
    [-8, 7] to a packed 4-bit IntxTensor (an int8-quantized tensor always uses |q| = 127
    somewhere in every block, so the range test cannot misfire on int8 weights)."""
    import coreai_torch.converter as C
    from coreai_torch._compression._intx import IntxTensor

    if getattr(C.inject_subbyte_tensors, "_voixful_patched", False):
        return
    orig = C.inject_subbyte_tensors

    def patched(program):
        orig(program)
        for name, t in list(program.state_dict.items()):
            if (name.endswith("quantized_data") and type(t) is torch.Tensor and t.dtype == torch.int8
                    and t.numel() and int(t.min()) >= -8 and int(t.max()) <= 7):
                program.state_dict[name] = IntxTensor.from_unpacked(t, 4)
                zp = name[: -len("quantized_data")] + "zero_point"
                z = program.state_dict.get(zp)
                if z is not None and type(z) is torch.Tensor and z.dtype == torch.int8:
                    program.state_dict[zp] = IntxTensor.from_unpacked(z, 4)
        return program

    patched._voixful_patched = True
    C.inject_subbyte_tensors = patched
