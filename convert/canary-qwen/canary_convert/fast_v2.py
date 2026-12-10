"""Canary-Qwen 2.5B v2 graphs: the Parakeet / Nemotron FastConformer encoder recipe and the
Qwen3-ASR v3 decode design (convert/qwen3-asr fast3.py), sharing one loop between the ASR
pass and the `--bullets` formatting pass.

  encode_<W>(mel [1, 128, W] f32, mel_length [1] i32) -> audio_embeds [1, W/8, 2048] f16
      NeMo FastConformer (32 layers, d 1024) + the SALM 1024 -> 2048 projection; fp16
      activations, int8-b32 Linears, fused q/k/v, the rel-pos term as the SDPA additive mask
      with `linear_pos(pos_emb)` precomputed, BatchNorm folded, pointwise convs as Linears
      (`parakeet_convert.models.use_fast_graph`).
  prefill_cq_<W>(audio_embeds [1, W/8, 2048] f16, rows [1] i32) -> first, plen, kv [2, L, KV, BMAX, D]
      ASR prompt [pre ; audio[:rows] ; post], LoRA-merged weights (fast3.FastQ3PrefillForCoreAI).
  prefill_cqfmt_<B>(ids [B] i32, n [1] i32) -> first, plen, kv
      the formatting prompt (token ids only), pristine Qwen3 weights (LoRA dropped).
  decode_cq(first, plen, kv, mode [1] i32, maxn [1] i32) -> seq [N] i32, n [1] i32
      the asset's ONLY loop function (MPSGraph WhileOpHandler rule), the fast3 two-level
      loop with the Metal GQA kernel. LoRA touches only q_proj / v_proj, so every weight
      is shared between the two passes except q/v: `mode` 1 = ASR (LoRA-merged), 0 =
      formatting (pristine). How the q/v choice is made is `qv` (see CanaryLoop).

The LLM side reuses convert/qwen3-asr (`qwen3_asr_convert.fast` / `fast3`) by path.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_CONVERT = Path(__file__).resolve().parents[2]
for _p in (_CONVERT / "qwen3-asr", _CONVERT / "parakeet-tdt"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from qwen3_asr_convert import fast, fast3  # noqa: E402
from qwen3_asr_convert.fast import DT, REPEAT_WINDOW, _cat_linear, _rms, _rope  # noqa: E402

EOS_IDS = [151645]          # <|im_end|> (SALM.generate: eos_token_id = text_eos_id)
MAX_NEW = 384               # the formatting pass cap; the ASR pass is capped at 256 via `maxn`
NO_THINK = [151667, 271, 151668, 271]


# ---------------------------------------------------------------- encoder


class CanaryEncodeForCoreAI(nn.Module):
    def __init__(self, encoder: nn.Module, proj: nn.Module, frames: int):
        super().__init__()
        assert frames % 8 == 0
        self.encoder, self.proj, self.W = encoder, proj, frames

    def forward(self, mel, mel_length):
        enc, _ = self.encoder(audio_signal=mel.to(DT), length=mel_length)
        return self.proj(enc.transpose(1, 2))


def encode_example(m: CanaryEncodeForCoreAI):
    return (torch.zeros(1, 128, m.W), torch.tensor([m.W], dtype=torch.int32))


# ---------------------------------------------------------------- LLM


def _fix_cfg(cfg):
    if getattr(cfg, "rope_theta", None) is None:
        cfg.rope_theta = float(cfg.rope_parameters["rope_theta"])


class _Thinker(nn.Module):
    """Adapter: fast.FastQ3LM reads `thinker.model` (embed_tokens, layers, norm, config)."""

    def __init__(self, hf_causal_lm):
        super().__init__()
        self.model = hf_causal_lm.model


def build_lm(llm_asr, llm_plain):
    """FastQ3LM over the LoRA-merged Qwen3 plus, per layer, `qkv_plain` (pristine q/k/v)."""
    _fix_cfg(llm_asr.model.config)
    emb = llm_asr.model.embed_tokens.weight
    assert torch.equal(llm_asr.lm_head.weight, emb), "lm_head is not tied to the embedding"
    lm = fast.FastQ3LM(_Thinker(llm_asr))
    for layer, src in zip(lm.layers, llm_plain.model.layers):
        a = src.self_attn
        layer.qkv_plain = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
    return lm


class _PlainQKVProbe(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.qkvs = nn.ModuleList([l.qkv_plain for l in lm.layers])

    def forward(self, x):
        return sum(q(x).sum() for q in self.qkvs)


def quantize_lm(lm):
    """int8-b32 on every LLM Linear (the pristine q/k/v too); returns the quantized lm."""
    ex = (torch.zeros(1, lm.hidden, dtype=DT),)
    plain = [l.qkv_plain for l in lm.layers]
    for l in lm.layers:
        del l.qkv_plain
    lm = fast.quantize_int8_b32(fast.Q3StepProbe(lm).eval(), ex).lm
    probe = _PlainQKVProbe.__new__(_PlainQKVProbe)
    nn.Module.__init__(probe)
    probe.qkvs = nn.ModuleList(plain)
    probe = fast.quantize_int8_b32(probe.eval(), ex)
    for l, q in zip(lm.layers, probe.qkvs):
        l.qkv_plain = q
    return lm


def plain_view(lm):
    """A shallow copy of `lm` whose layers use the pristine q/k/v (all else shared)."""
    v = copy.copy(lm)
    v._modules = dict(lm._modules)
    layers = []
    for l in lm.layers:
        c = copy.copy(l)
        c._modules = dict(l._modules)
        c._modules["qkv"] = l.qkv_plain
        layers.append(c)
    v._modules["layers"] = nn.ModuleList(layers)
    return v


class CanaryFmtPrefillForCoreAI(nn.Module):
    """prefill_cqfmt_<B>(ids [B] i32, n [1] i32) -> first [1] i32, plen [1] i32, kv [2, L, KV, BMAX, D]."""

    def __init__(self, lm_plain, B: int, bmax: int):
        super().__init__()
        assert B <= bmax
        self.lm, self.B, self.BMAX = lm_plain, B, bmax
        self.register_buffer("arangeB", torch.arange(B, dtype=torch.int32))
        self.register_buffer("causal", torch.ones(B, B, dtype=torch.bool).tril().view(1, 1, B, B))

    def forward(self, ids, n):
        lm = self.lm
        h = lm.embed(ids.to(torch.int64)).unsqueeze(0)
        cos, sin = lm.rope(self.arangeB)
        ks, vs = [], []
        for layer in lm.layers:
            h, k, v = layer.prefill(h, cos, sin, self.causal)
            ks.append(k)
            vs.append(v)
        last = torch.index_select(h[0], 0, (n - 1).to(torch.int64))
        first = lm.head(last).to(torch.int32)
        kv = torch.stack([torch.cat(ks, 0), torch.cat(vs, 0)], 0)
        if self.BMAX > self.B:
            kv = torch.cat([kv, torch.zeros(2, lm.L, lm.KV, self.BMAX - self.B, lm.D, dtype=DT)], dim=3)
        return first, n.to(torch.int32), kv


def fmt_prefill_example(m):
    return (torch.zeros(m.B, dtype=torch.int32), torch.tensor([m.B], dtype=torch.int32))


class CanaryLoop(fast3.FastQ3Loop2ForCoreAI):
    """decode_cq(first, plen, kv, mode, maxn) -> seq, n. `qv` picks how a step gets its q/k/v:
      "cond": per layer `torch.cond(mode, qkv_asr, qkv_plain)` (only one GEMV runs);
      "both": both GEMVs, blended by mode (no control flow);
      "asr":  ASR weights only (the formatting pass would be wrong; speed reference)."""

    def __init__(self, lm, bmax, max_new, eos, blk=16, qv="cond", nostop=False):
        super().__init__(lm, bmax, max_new, eos, blk=blk, nostop=nostop)
        self.qv = qv

    def _qkv(self, layer, h, cos, sin, mode_b, mode_h):
        H, KV, D = layer.H, layer.KV, layer.D
        xn = _rms(h.view(1, 1, -1), layer.w1, layer.eps)
        if self.qv == "cond":
            x = torch.cond(mode_b, lambda t: layer.qkv(t), lambda t: layer.qkv_plain(t), (xn,))
        elif self.qv == "both":
            x = layer.qkv_plain(xn) + (layer.qkv(xn) - layer.qkv_plain(xn)) * mode_h
        else:
            x = layer.qkv(xn)
        x = x.view(1, 1, H + 2 * KV, D)
        qk = _rope(_rms(x[:, :, :H + KV], layer.wqk, layer.eps).transpose(1, 2), cos, sin)
        return qk[:, :H], qk[:, H:], x[:, :, H + KV:].transpose(1, 2)

    def forward(self, first, plen, kv, mode, maxn):
        from torch._higher_order_ops.while_loop import while_loop

        lm = self.lm
        L, KV, D, N, W, B, H = lm.L, self.KV, self.D, self.N, REPEAT_WINDOW, self.BLK, self.H
        arange_n, arange_w, arange_k = self.arangeN, self.arangeW, self.arangeK
        lim = torch.clamp(maxn, max=N)
        mode_b = (mode > 0).any()
        mode_h = (mode > 0).to(DT).view(1, 1)

        def step(n, j, seq, g, blk):
            m = n + j
            pos = plen + m - 1
            tok = torch.gather(seq, 0, (m - 1).to(torch.int64)).to(torch.int64)
            h = lm.embed(tok)
            cos, sin = lm.rope(pos)
            ng = (n - 1).to(torch.int32)
            nb = j.to(torch.int32)
            nks, nvs = [], []
            for li, layer in enumerate(lm.layers):
                q, k, v = self._qkv(layer, h, cos, sin, mode_b, mode_h)
                o = self._kerns[li].torch_custom_op(q, kv, kv, g, g, blk, blk, k, v.contiguous(), plen, ng, nb,
                                                    self.a_grid, self.a_tg, self.a_shape)
                h = h + layer.o(o.reshape(1, H * D))
                h = layer.mlp(h)
                nks.append(k)
                nvs.append(v)
            nxt = lm.head(h).to(torch.int32)
            new = torch.stack([torch.cat(nks, 0), torch.cat(nvs, 0)], 0)
            idx = j.view(1, 1, 1, 1, 1).expand(2, L, KV, 1, D).to(torch.int64)
            blk = blk.scatter(3, idx, new)
            seq = torch.where(arange_n == m, nxt, seq)
            if self.nostop:
                return seq, blk, torch.zeros(1, dtype=torch.int32, device=seq.device)
            win = torch.gather(seq, 0, torch.clamp(arange_w + (m - W), min=0).to(torch.int64))
            rep = ((win[1:] == win[:-1]).all() | (win[2:] == win[:-2]).all() | (win[3:] == win[:-3]).all())
            rep = rep.view(1) & (m >= W)
            return seq, blk, (fast3._is_eos(nxt, self.eos) | rep).to(torch.int32)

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
        stop0 = torch.zeros(1, dtype=torch.int32, device=dev) if self.nostop else fast3._is_eos(first, self.eos).to(torch.int32)
        init = (torch.ones(1, dtype=torch.int32, device=dev), stop0, seq0,
                torch.zeros(2, L, KV, self.NG, D, dtype=DT, device=dev))
        n, _, seq, _ = while_loop(ocond, obody, init)
        return seq, n


def loop_example(m: CanaryLoop):
    return (torch.zeros(1, dtype=torch.int32), torch.tensor([m.BMAX - 8], dtype=torch.int32),
            torch.zeros(2, m.lm.L, m.KV, m.BMAX, m.D, dtype=DT), torch.ones(1, dtype=torch.int32),
            torch.tensor([256], dtype=torch.int32))


LOOP_INPUTS, LOOP_OUTPUTS = ["first", "plen", "kv", "mode", "maxn"], ["seq", "n"]
FMT_INPUTS = ["ids", "n"]
