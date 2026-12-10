"""Whisper v2 graphs: `whisper_encode_kv` + `whisper_decode_k<K>`.

The 0.x assets (`whisper_encode` + `whisper_decode`, models.py) run one
decoder step per dispatch with the fp32 self-attention cache passed in and out
and the cross-attention K/V recomputed from the encoder output in every layer
at every step. The v2 graphs follow the Cohere Transcribe 2 recipe
(convert/cohere-transcribe-2/README.md):

  whisper_encode_kv(input_features [1, n_mels, 3000] f32)
      -> cross_k, cross_v [L, H, 1500, D] f16
     the encoder plus every decoder layer's cross-attention K/V projection, once
     per pass (one fused Linear for all layers);

  whisper_decode_k<K>(toks [K] i32, nforced [1] i32, pos [1] i32,
                      cross_k, cross_v [L, H, 1500, D] f16,
                      k_cache, v_cache [L, H, M, D] f16)
      -> tokens [K] i32, new_k, new_v [L, H, K, D] f16
     K greedy steps per dispatch. Step j runs position pos + j on toks[j] while
     j < nforced (the forced prompt) and on step j-1's in-graph choice
     otherwise; tokens[j] is the choice after step j. The caches are read-only
     inputs (rows < pos are valid); the K new rows come back for the host to
     copy in at pos.

The greedy rule is the 0.x engine's, in-graph: the best text token
(ids < eot) unless the <|endoftext|> logit is at least as large, then eot.

Both graphs use fused q/k/v Linears, `F.scaled_dot_product_attention` (Core
AI's composite SDPA) and fp16 activations; LayerNorm is a single core op.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

KV_DTYPE = torch.float16
def _cat_linear(linears: list[nn.Linear]) -> nn.Linear:
    w = torch.cat([l.weight.detach() for l in linears], 0)
    out = nn.Linear(w.shape[1], w.shape[0], bias=True)
    out.weight.data.copy_(w)
    out.bias.data.copy_(torch.cat([
        l.bias.detach() if l.bias is not None else torch.zeros(l.weight.shape[0]) for l in linears]))
    return out


class _EncLayer(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        a = layer.self_attn
        self.H, self.D = a.num_heads, a.head_dim
        self.ln1 = layer.self_attn_layer_norm
        self.qkv = _cat_linear([a.q_proj, a.k_proj, a.v_proj])
        self.out = a.out_proj
        self.ln2 = layer.final_layer_norm
        self.fc1, self.fc2 = layer.fc1, layer.fc2

    def forward(self, h):
        T, H, D = h.shape[1], self.H, self.D
        x = self.qkv(self.ln1(h)).view(1, T, 3 * H, D).transpose(1, 2)
        o = F.scaled_dot_product_attention(x[:, :H], x[:, H:2 * H], x[:, 2 * H:], scale=D ** -0.5)
        h = h + self.out(o.transpose(1, 2).reshape(1, T, H * D))
        return h + self.fc2(F.gelu(self.fc1(self.ln2(h))))


class WhisperEncodeKV(nn.Module):
    """input_features [1, n_mels, 3000] f32 -> cross_k, cross_v [L, H, T, D] f16."""

    def __init__(self, model: nn.Module):
        super().__init__()
        enc, dec = model.model.encoder, model.model.decoder
        self.conv1, self.conv2 = enc.conv1, enc.conv2
        self.register_buffer("pos", enc.embed_positions.weight.detach().clone())
        self.layers = nn.ModuleList([_EncLayer(l) for l in enc.layers])
        self.ln = enc.layer_norm
        cross = [l.encoder_attn for l in dec.layers]
        self.L = len(cross)
        self.H, self.D = cross[0].num_heads, cross[0].head_dim
        # [K_0 .. K_{L-1} | V_0 .. V_{L-1}] (k_proj has no bias)
        self.cross_kv = _cat_linear([c.k_proj for c in cross] + [c.v_proj for c in cross])

    def forward(self, input_features):
        dt = self.pos.dtype
        x = F.gelu(self.conv1(input_features.to(dt)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)                       # [1,T,d]
        h = x + self.pos
        for layer in self.layers:
            h = layer(h)
        e = self.ln(h)
        T, L, H, D = e.shape[1], self.L, self.H, self.D
        kv = self.cross_kv(e).view(T, 2 * L, H, D).permute(1, 2, 0, 3)   # [2L,H,T,D]
        return kv[:L].to(KV_DTYPE), kv[L:].to(KV_DTYPE)


class WhisperDecodeK(nn.Module):
    """K greedy decoder steps per dispatch (see the module docstring)."""

    def __init__(self, model: nn.Module, k: int, max_cache: int, eot: int, t_enc: int):
        super().__init__()
        dec = model.model.decoder
        self.embed = dec.embed_tokens
        self.register_buffer("pos_table", dec.embed_positions.weight.detach().clone())
        self.ln_f = dec.layer_norm
        a0 = dec.layers[0].self_attn
        self.L, self.H, self.D = len(dec.layers), a0.num_heads, a0.head_dim
        self.k, self.M, self.eot, self.t_enc = k, max_cache, eot, t_enc
        self.ln1 = nn.ModuleList([l.self_attn_layer_norm for l in dec.layers])
        self.qkv = nn.ModuleList([_cat_linear([l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj])
                                  for l in dec.layers])
        self.o = nn.ModuleList([l.self_attn.out_proj for l in dec.layers])
        self.ln2 = nn.ModuleList([l.encoder_attn_layer_norm for l in dec.layers])
        self.cq = nn.ModuleList([l.encoder_attn.q_proj for l in dec.layers])
        self.co = nn.ModuleList([l.encoder_attn.out_proj for l in dec.layers])
        self.ln3 = nn.ModuleList([l.final_layer_norm for l in dec.layers])
        self.fc1 = nn.ModuleList([l.fc1 for l in dec.layers])
        self.fc2 = nn.ModuleList([l.fc2 for l in dec.layers])
        # the tied output projection as its own Linear, so --dec-quantize covers it
        # (the embedding gather keeps the float table)
        self.lm_head = nn.Linear(self.embed.weight.shape[1], self.embed.weight.shape[0], bias=False)
        self.lm_head.weight.data.copy_(self.embed.weight.detach())
        self.register_buffer("arangeM", torch.arange(max_cache, dtype=torch.int32))
        self.register_buffer("arangeK", torch.arange(k, dtype=torch.int32))

    def _greedy(self, x):
        """[1, d] -> [1] int64: the best text token unless eot scores at least as high."""
        logits = self.lm_head(self.ln_f(x)).float()                             # [1, vocab]
        text = logits[:, :self.eot]
        best = torch.argmax(text, dim=-1)
        best_v = torch.amax(text, dim=-1)
        return torch.where(logits[:, self.eot] >= best_v, torch.full_like(best, self.eot), best)

    def forward(self, toks, nforced, pos, cross_k, cross_v, k_cache, v_cache):
        # Written for a small op count (the decode is CPU-encode bound: every op
        # costs ~9 us of CPU encode on the GPU path): activations stay 2-D [1, d] so each Linear is
        # one addmm, per-layer cache / cross views are hoisted out of the step
        # loop, and each layer keeps one running concatenation of its new rows.
        K, H, D = self.k, self.H, self.D
        hidden = H * D
        scale = D ** -0.5
        cache_ok = (self.arangeM < pos.reshape(1)).view(1, 1, 1, self.M)
        forced = self.arangeK < nforced.reshape(1)
        kc = [k_cache[li].unsqueeze(0) for li in range(self.L)]                # [1,H,M,D]
        vc = [v_cache[li].unsqueeze(0) for li in range(self.L)]
        ck = [cross_k[li].unsqueeze(0) for li in range(self.L)]
        cv = [cross_v[li].unsqueeze(0) for li in range(self.L)]
        new_k: list = [None] * self.L                                          # [1,H,j+1,D]
        new_v: list = [None] * self.L
        outs = []
        prev = toks[0:1].to(torch.int64)
        for j in range(K):
            tok = toks[0:1].to(torch.int64) if j == 0 else torch.where(
                forced[j:j + 1], toks[j:j + 1].to(torch.int64), prev)
            p = pos.to(torch.int64).reshape(1) + j
            x = self.embed(tok) + F.embedding(p, self.pos_table)                # [1,d]
            mask = torch.cat([cache_ok, torch.ones(1, 1, 1, j + 1, dtype=torch.bool)], dim=-1)
            for li in range(self.L):
                qkv = self.qkv[li](self.ln1[li](x)).view(1, 3 * H, 1, D)
                k, v = qkv[:, H:2 * H], qkv[:, 2 * H:]
                new_k[li] = k if j == 0 else torch.cat([new_k[li], k], dim=2)
                new_v[li] = v if j == 0 else torch.cat([new_v[li], v], dim=2)
                kl = torch.cat([kc[li], new_k[li]], dim=2)
                vl = torch.cat([vc[li], new_v[li]], dim=2)
                o = F.scaled_dot_product_attention(qkv[:, :H], kl, vl, attn_mask=mask, scale=scale)
                x = x + self.o[li](o.view(1, hidden))
                q = self.cq[li](self.ln2[li](x)).view(1, H, 1, D)
                o = F.scaled_dot_product_attention(q, ck[li], cv[li], scale=scale)
                x = x + self.co[li](o.view(1, hidden))
                x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
            prev = self._greedy(x)
            outs.append(prev)
        tokens = torch.cat(outs).to(torch.int32)
        nk = torch.cat(new_k, dim=0)                                            # [L,H,K,D]
        nv = torch.cat(new_v, dim=0)
        return tokens, nk, nv


class WhisperPrefillK(WhisperDecodeK):
    """The first dispatch of a pass, `whisper_prefill_p<P>k<K>`: the P-token
    forced prompt in ONE parallel pass (causal self-attention), then K greedy
    steps — the prompt costs about one step instead of P.

    (toks [P] i32, cross_k, cross_v [L,H,T,D] f16)
        -> tokens [K+1] i32, new_k, new_v [L,H,P+K,D] f16

    tokens[0] is the choice after the prompt (position P), tokens[j+1] the
    choice after step j (position P + j on tokens[j]); new_k / new_v are the
    cache rows for positions 0 .. P+K-1."""

    def __init__(self, model, p: int, k: int, max_cache: int, eot: int, t_enc: int):
        super().__init__(model, k, max_cache, eot, t_enc)
        self.p = p
        self.register_buffer("causal", torch.ones(p, p, dtype=torch.bool).tril().view(1, 1, p, p))

    def forward(self, toks, cross_k, cross_v):
        P, K, H, D = self.p, self.k, self.H, self.D
        hidden = H * D
        scale = D ** -0.5
        ck = [cross_k[li].unsqueeze(0) for li in range(self.L)]
        cv = [cross_v[li].unsqueeze(0) for li in range(self.L)]
        rows_k, rows_v = [None] * self.L, [None] * self.L
        x = self.embed(toks.to(torch.int64)) + self.pos_table[:P]                # [P,d]
        for li in range(self.L):
            qkv = self.qkv[li](self.ln1[li](x)).view(P, 3 * H, D).transpose(0, 1).unsqueeze(0)   # [1,3H,P,D]
            rows_k[li], rows_v[li] = qkv[:, H:2 * H], qkv[:, 2 * H:]
            o = F.scaled_dot_product_attention(qkv[:, :H], rows_k[li], rows_v[li], attn_mask=self.causal,
                                               scale=scale)
            x = x + self.o[li](o.squeeze(0).transpose(0, 1).reshape(P, hidden))
            q = self.cq[li](self.ln2[li](x)).view(P, H, D).transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, ck[li], cv[li], scale=scale)
            x = x + self.co[li](o.squeeze(0).transpose(0, 1).reshape(P, hidden))
            x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
        prev = self._greedy(x[P - 1:P])
        outs = [prev]
        for j in range(K):
            x = self.embed(prev) + self.pos_table[P + j:P + j + 1]
            for li in range(self.L):
                qkv = self.qkv[li](self.ln1[li](x)).view(1, 3 * H, 1, D)
                rows_k[li] = torch.cat([rows_k[li], qkv[:, H:2 * H]], dim=2)
                rows_v[li] = torch.cat([rows_v[li], qkv[:, 2 * H:]], dim=2)
                o = F.scaled_dot_product_attention(qkv[:, :H], rows_k[li], rows_v[li], scale=scale)
                x = x + self.o[li](o.view(1, hidden))
                q = self.cq[li](self.ln2[li](x)).view(1, H, 1, D)
                o = F.scaled_dot_product_attention(q, ck[li], cv[li], scale=scale)
                x = x + self.co[li](o.view(1, hidden))
                x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
            prev = self._greedy(x)
            outs.append(prev)
        tokens = torch.cat(outs).to(torch.int32)
        return tokens, torch.cat(rows_k, dim=0).to(KV_DTYPE), torch.cat(rows_v, dim=0).to(KV_DTYPE)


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


class WhisperDecodeLoop(WhisperDecodeK):
    """`whisper_decode_loop`: the whole greedy decode in ONE dispatch, as an
    in-graph while loop (torch `while_loop` -> `coreai.while_`), which the GPU
    delegate encodes once and iterates on the device — the per-op CPU encode cost
    of `whisper_decode_k<K>` is paid once per pass instead of once per step, and
    no step runs past <|endoftext|>.

    (seq0 [M] i32, nforced [1] i32, limit [1] i32, cross_k, cross_v [L,H,T,D] f16)
        -> seq [M] i32, n [1] i32

    seq0 holds the forced prompt in its first `nforced` slots. Step i feeds seq[i]
    at position i and writes its greedy choice (the 0.x rule) to seq[i + 1] once
    i + 1 >= nforced; the loop stops after the step whose choice is <|endoftext|>
    or when i reaches `limit` (M - 1). n = steps run. The self-attention cache
    [L,H,M,D] f16 is a loop-carried value: each step attends to rows < i plus its
    own new row and then scatters its L rows in at i."""

    def __init__(self, model, max_cache: int, eot: int, t_enc: int, prompt: int = 0):
        super().__init__(model, 1, max_cache, eot, t_enc)
        # prompt > 0: the first `prompt` positions run as ONE parallel (causal) pass
        # before the loop, which then starts at i = prompt (the engine always passes
        # nforced == prompt).
        self.prompt = prompt
        if prompt:
            self.register_buffer("causal", torch.ones(prompt, prompt, dtype=torch.bool).tril().view(1, 1, prompt, prompt))

    def _prefill(self, seq0, cross_k, cross_v):
        """Positions 0 .. P-1 in one pass -> (first choice [1] i32, kc, vc [L,H,M,D])."""
        P, L, H, D, M = self.prompt, self.L, self.H, self.D, self.M
        hidden, scale = H * D, D ** -0.5
        x = self.embed(seq0[:P].to(torch.int64)) + self.pos_table[:P]                     # [P,d]
        rows_k, rows_v = [], []
        for li in range(L):
            qkv = self.qkv[li](self.ln1[li](x)).view(P, 3 * H, D).transpose(0, 1).unsqueeze(0)   # [1,3H,P,D]
            rows_k.append(qkv[:, H:2 * H])
            rows_v.append(qkv[:, 2 * H:])
            o = F.scaled_dot_product_attention(qkv[:, :H], rows_k[-1], rows_v[-1], attn_mask=self.causal, scale=scale)
            x = x + self.o[li](o.squeeze(0).transpose(0, 1).reshape(P, hidden))
            q = self.cq[li](self.ln2[li](x)).view(P, H, D).transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(q, cross_k[li:li + 1], cross_v[li:li + 1], scale=scale)
            x = x + self.co[li](o.squeeze(0).transpose(0, 1).reshape(P, hidden))
            x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
        first = self._greedy(x[P - 1:P]).to(torch.int32)
        pad = torch.zeros(L, H, M - P, D, dtype=KV_DTYPE)
        kc = torch.cat([torch.cat(rows_k, 0).to(KV_DTYPE), pad], dim=2)
        vc = torch.cat([torch.cat(rows_v, 0).to(KV_DTYPE), pad], dim=2)
        return first, kc, vc

    def forward(self, seq0, nforced, limit, cross_k, cross_v):
        from torch._higher_order_ops.while_loop import while_loop

        L, H, D, M = self.L, self.H, self.D, self.M
        hidden, scale = H * D, D ** -0.5
        arange_m = self.arangeM

        def cond(i, stop, seq, kc, vc):
            return ((i < limit) & (stop == 0)).any()

        def layers(i, x, kc, vc):
            """The decoder stack at position i (cache rows < i plus its own new row)."""
            mask = torch.cat([(arange_m < i).view(1, 1, 1, M), torch.ones(1, 1, 1, 1, dtype=torch.bool)], dim=-1)
            nks, nvs = [], []
            for li in range(L):
                qkv = self.qkv[li](self.ln1[li](x)).view(1, 3 * H, 1, D)
                k, v = qkv[:, H:2 * H], qkv[:, 2 * H:]
                nks.append(k)
                nvs.append(v)
                o = F.scaled_dot_product_attention(qkv[:, :H], torch.cat([kc[li:li + 1], k], dim=2),
                                                   torch.cat([vc[li:li + 1], v], dim=2), attn_mask=mask, scale=scale)
                x = x + self.o[li](o.view(1, hidden))
                q = self.cq[li](self.ln2[li](x)).view(1, H, 1, D)
                o = F.scaled_dot_product_attention(q, cross_k[li:li + 1], cross_v[li:li + 1], scale=scale)
                x = x + self.co[li](o.view(1, hidden))
                x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
            return x, torch.cat(nks, 0), torch.cat(nvs, 0)

        def body(i, stop, seq, kc, vc):
            tok = torch.gather(seq, 0, i).to(torch.int64)                                 # [1]
            x = self.embed(tok) + F.embedding(i.to(torch.int64), self.pos_table)          # [1,d]
            x, nk, nv = layers(i, x, kc, vc)
            nxt = self._greedy(x).to(torch.int32)                                          # [1]
            idx = i.view(1, 1, 1, 1).expand(L, H, 1, D).to(torch.int64)
            kc = kc.scatter(2, idx, nk)
            vc = vc.scatter(2, idx, nv)
            gen = (i + 1) >= nforced
            seq = torch.where(gen & (arange_m == i + 1), nxt, seq)
            return i + 1, (gen & (nxt == self.eot)).to(torch.int32), seq, kc, vc

        if self.prompt:
            P = self.prompt
            first, kc0, vc0 = self._prefill(seq0, cross_k, cross_v)
            gen = nforced <= P
            seq0 = torch.where(gen & (arange_m == P), first, seq0)
            init = (torch.full((1,), P, dtype=torch.int32), (gen & (first == self.eot)).to(torch.int32),
                    seq0, kc0, vc0)
        else:
            init = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), seq0,
                    torch.zeros(L, H, M, D, dtype=KV_DTYPE), torch.zeros(L, H, M, D, dtype=KV_DTYPE))
        i, _, seq, _, _ = while_loop(cond, body, init)
        return seq, i


# ------------------------------------------------------------ custom Metal decode attention

# Index order of Metal 4 `tensor` element access relative to torch's (row-major) order:
# "rev" = innermost dimension first (t[d, m, h, l] for a torch [l, h, m, d] tensor).
METAL_INDEX_ORDER = "rev"


def _ix(*idx):
    return ", ".join(reversed(idx)) if METAL_INDEX_ORDER == "rev" else ", ".join(idx)


_ATTN_SRC = f"""
    // one threadgroup (256 threads) per head; M + 1 <= 256, D == 64
    const int h = int(tg.x);
    const int t = int(tid.x);
    const int nv = min(int(nvalid[{_ix('0')}]), MROWS);
    threadgroup float p[256];
    threadgroup float red[8];
    threadgroup float part[4 * 64];
    float sc = -INFINITY;
    if (t < nv) {{
        float acc = 0.0f;
        for (int d = 0; d < 64; ++d)
            acc += float(q[{_ix('0', 'h', '0', 'd')}]) * float(kc[{_ix('LI', 'h', 't', 'd')}]);
        sc = acc * SCALE;
    }} else if (t == MROWS) {{
        float acc = 0.0f;
        for (int d = 0; d < 64; ++d)
            acc += float(q[{_ix('0', 'h', '0', 'd')}]) * float(kn[{_ix('0', 'h', '0', 'd')}]);
        sc = acc * SCALE;
    }}
    float mx = simd_max(sc);
    if ((t & 31) == 0) red[t >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = red[0];
    for (int j = 1; j < 8; ++j) mx = max(mx, red[j]);
    float e = (t < nv || t == MROWS) ? exp(sc - mx) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = simd_sum(e);
    if ((t & 31) == 0) red[t >> 5] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm = 0.0f;
    for (int j = 0; j < 8; ++j) sm += red[j];
    p[t] = e / sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int d = t & 63;
    const int pr = t >> 6;
    float acc = 0.0f;
    for (int m = pr; m < nv; m += 4)
        acc += p[m] * float(vc[{_ix('LI', 'h', 'm', 'd')}]);
    if (pr == 0) acc += p[MROWS] * float(vn[{_ix('0', 'h', '0', 'd')}]);
    part[pr * 64 + d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 64) {{
        float o_ = part[t] + part[64 + t] + part[128 + t] + part[192 + t];
        o[{_ix('0', 'h', '0', 't')}] = half(o_);
    }}
"""

_XATTN_SRC = f"""
    // cross-attention for one decode step: one threadgroup (1024 threads) per head, D == 64,
    // T keys; scores by simdgroup (32 lanes x 2 dims per key, coalesced), softmax, then
    // 16 partial sums per output dim
    const int h = int(tg.x);
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    threadgroup float p[TKEYS];
    threadgroup float red[32];
    threadgroup float part[16 * 64];
    const float q0 = float(q[{_ix('0', 'h', '0', 'lane')}]);
    const float q1 = float(q[{_ix('0', 'h', '0', 'lane + 32')}]);
    float mloc = -INFINITY;
    for (int m = sg; m < TKEYS; m += 32) {{
        float a = q0 * float(ck[{_ix('LI', 'h', 'm', 'lane')}]) + q1 * float(ck[{_ix('LI', 'h', 'm', 'lane + 32')}]);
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
    for (int m = t; m < TKEYS; m += 1024) {{ float e = exp(p[m] - mx); p[m] = e; sl += e; }}
    sl = simd_sum(sl);
    if (lane == 0) red[sg] = sl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sm = 0.0f;
    for (int j = 0; j < 32; ++j) sm += red[j];
    const int d = t & 63;
    const int pr = t >> 6;
    float acc = 0.0f;
    for (int m = pr; m < TKEYS; m += 16)
        acc += p[m] * float(cv[{_ix('LI', 'h', 'm', 'd')}]);
    part[pr * 64 + d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 64) {{
        float o_ = 0.0f;
        for (int j = 0; j < 16; ++j) o_ += part[j * 64 + t];
        o[{_ix('0', 'h', '0', 't')}] = half(o_ / sm);
    }}
"""

_XATTN_KERNELS: dict = {}

XSPLIT = 8   # key chunks per head for the split cross-attention

_XA_SRC = f"""
    // split cross-attention, pass 1: threadgroup (256 threads) = (head, chunk of CHUNK keys)
    const int g = int(tg.x);
    const int h = g / NSPLIT;
    const int c = g - h * NSPLIT;
    const int t = int(tid.x);
    const int lane = t & 31;
    const int sg = t >> 5;
    const int m0 = c * CHUNK;
    const int m1 = min(m0 + CHUNK, TKEYS);
    threadgroup float p[CHUNK];
    threadgroup float red[8];
    threadgroup float part[4 * 64];
    const float q0 = float(q[{_ix('0', 'h', '0', 'lane')}]);
    const float q1 = float(q[{_ix('0', 'h', '0', 'lane + 32')}]);
    float mloc = -INFINITY;
    for (int m = m0 + sg; m < m1; m += 8) {{
        float a = q0 * float(ck[{_ix('LI', 'h', 'm', 'lane')}]) + q1 * float(ck[{_ix('LI', 'h', 'm', 'lane + 32')}]);
        a = simd_sum(a) * SCALE;
        if (lane == 0) p[m - m0] = a;
        mloc = max(mloc, a);
    }}
    if (lane == 0) red[sg] = mloc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = red[0];
    for (int j = 1; j < 8; ++j) mx = max(mx, red[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sl = 0.0f;
    for (int m = t; m < m1 - m0; m += 256) {{ float e = exp(p[m] - mx); p[m] = e; sl += e; }}
    sl = simd_sum(sl);
    if (lane == 0) red[sg] = sl;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int d = t & 63;
    const int pr = t >> 6;
    float acc = 0.0f;
    for (int m = m0 + pr; m < m1; m += 4)
        acc += p[m - m0] * float(cv[{_ix('LI', 'h', 'm', 'd')}]);
    part[pr * 64 + d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 64) {{
        acc_out[{_ix('0', 'h', 'c', 't')}] = part[t] + part[64 + t] + part[128 + t] + part[192 + t];
    }}
    if (t == 0) {{
        float sm = 0.0f;
        for (int j = 0; j < 8; ++j) sm += red[j];
        ml[{_ix('0', 'h', 'c', '0')}] = mx;
        ml[{_ix('0', 'h', 'c', '1')}] = sm;
    }}
"""

_XB_SRC = f"""
    // split cross-attention, pass 2: one threadgroup (64 threads) per head combines the chunks
    const int h = int(tg.x);
    const int t = int(tid.x);
    float M = -INFINITY;
    for (int c = 0; c < NSPLIT; ++c) M = max(M, ml[{_ix('0', 'h', 'c', '0')}]);
    float num = 0.0f, den = 0.0f;
    for (int c = 0; c < NSPLIT; ++c) {{
        const float w = exp(ml[{_ix('0', 'h', 'c', '0')}] - M);
        num += w * acc_in[{_ix('0', 'h', 'c', 't')}];
        den += w * ml[{_ix('0', 'h', 'c', '1')}];
    }}
    o[{_ix('0', 'h', '0', 't')}] = half(num / den);
"""


def metal_xattn_split(t_keys: int, scale: float, li: int):
    """(pass 1, pass 2) kernels of the split cross-attention for one layer."""
    key = ("split", t_keys, li)
    if key in _XATTN_KERNELS:
        return _XATTN_KERNELS[key], _XATTN_KERNELS[key + ("b",)]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    chunk = -(-t_keys // XSPLIT)

    def ref_a(q: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H = q.shape[1]
        s_ = torch.matmul(q.float(), ck[li:li + 1].float().transpose(-1, -2)) * scale           # [1,H,1,T]
        s_ = torch.nn.functional.pad(s_, (0, chunk * XSPLIT - t_keys), value=float("-inf")).view(1, H, XSPLIT, chunk)
        mx = s_.amax(-1)
        e = torch.exp(s_ - mx.unsqueeze(-1))
        v = torch.nn.functional.pad(cv[li:li + 1].float(), (0, 0, 0, chunk * XSPLIT - t_keys)).view(1, H, XSPLIT, chunk, -1)
        acc = (e.unsqueeze(-1) * v).sum(-2)
        return torch.stack([mx, e.sum(-1)], -1), acc

    def ref_b(ml: torch.Tensor, acc_in: torch.Tensor) -> torch.Tensor:
        M = ml[..., 0].amax(-1, keepdim=True)
        w = torch.exp(ml[..., 0] - M)
        num = (w.unsqueeze(-1) * acc_in).sum(2, keepdim=True)
        den = (w * ml[..., 1]).sum(-1, keepdim=True).unsqueeze(-1)
        return (num / den).to(torch.float16)

    mp = [MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
          MetalParameter("tid", "uint3", "thread_position_in_threadgroup")]
    sub = lambda src: (src.replace("TKEYS", str(t_keys)).replace("CHUNK", str(chunk)).replace("NSPLIT", str(XSPLIT))
                       .replace("SCALE", f"{scale:.9g}f").replace("LI", str(li)))
    a = TorchMetalKernel(name=f"whisper_xa_t{t_keys}_l{li}", input_names=["q", "ck", "cv"],
                         result_names=["ml", "acc_out"], src=sub(_XA_SRC), torch_defn=ref_a, metal_params=mp)
    b = TorchMetalKernel(name=f"whisper_xb_t{t_keys}_l{li}", input_names=["ml", "acc_in"],
                         result_names=["o"], src=sub(_XB_SRC), torch_defn=ref_b, metal_params=mp)
    _XATTN_KERNELS[key], _XATTN_KERNELS[key + ("b",)] = a, b
    return a, b





def metal_xattn_kernel(t_keys: int, scale: float, li: int):
    """Decode cross-attention for one layer: softmax(q.K^T * scale) @ V over the layer's
    [T, D] rows of the [L, H, T, D] cross K/V (no slicing of the cross tensors)."""
    key = (t_keys, li)
    if key in _XATTN_KERNELS:
        return _XATTN_KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    def ref(q: torch.Tensor, ck: torch.Tensor, cv: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(torch.matmul(q.float(), ck[li:li + 1].float().transpose(-1, -2)) * scale, dim=-1)
        return torch.matmul(w, cv[li:li + 1].float()).to(q.dtype)

    src = _XATTN_SRC.replace("TKEYS", str(t_keys)).replace("SCALE", f"{scale:.9g}f").replace("LI", str(li))
    k = TorchMetalKernel(
        name=f"whisper_xattn_t{t_keys}_l{li}", input_names=["q", "ck", "cv"], result_names=["o"], src=src,
        torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    _XATTN_KERNELS[key] = k
    return k


_ATTN_KERNELS: dict = {}
import os as _os
_EXPERIMENT = _os.environ.get("WHISPER_LOOP_EXPERIMENT", "")   # microbenchmarks only


def metal_attn_kernel(m_rows: int, scale: float, li: int):
    """A decode self-attention kernel for one layer: o = softmax([q.K[:n] | q.k_new] * scale)
    @ [V[:n] | v_new], reading the layer's rows straight out of the [L, H, M, D] cache."""
    key = (m_rows, li)
    if key in _ATTN_KERNELS:
        return _ATTN_KERNELS[key]
    from coreai.authoring import MetalParameter
    from coreai_torch import TorchMetalKernel

    def ref(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, kn: torch.Tensor, vn: torch.Tensor,
            nvalid: torch.Tensor) -> torch.Tensor:
        K = torch.cat([kc[li:li + 1], kn], dim=2).float()
        V = torch.cat([vc[li:li + 1], vn], dim=2).float()
        valid = torch.cat([torch.arange(m_rows, device=q.device) < nvalid.reshape(1).to(q.device),
                           torch.ones(1, dtype=torch.bool, device=q.device)])
        sc = (torch.matmul(q.float(), K.transpose(-1, -2)) * scale).masked_fill(~valid, float("-inf"))
        return torch.matmul(torch.softmax(sc, dim=-1), V).to(q.dtype)

    src = _ATTN_SRC.replace("MROWS", str(m_rows)).replace("SCALE", f"{scale:.9g}f").replace("LI", str(li))
    k = TorchMetalKernel(
        name=f"whisper_attn_m{m_rows}_l{li}", input_names=["q", "kc", "vc", "kn", "vn", "nvalid"],
        result_names=["o"], src=src, torch_defn=ref,
        metal_params=[MetalParameter("tg", "uint3", "threadgroup_position_in_grid"),
                      MetalParameter("tid", "uint3", "thread_position_in_threadgroup")])
    _ATTN_KERNELS[key] = k
    return k


class WhisperDecodeLoop4(WhisperDecodeLoop):
    """`whisper_decode_loop[_m<M>]` v4: same contract as `WhisperDecodeLoop`, cheaper step.

    - Self-attention without concatenating the cache: the scores against the cache rows
      (rows >= i masked by an additive bias computed once per step) and against the
      step's own new row are concatenated (H x (M+1) values), one softmax, and the output
      is p[:M] @ V_cache + p[M] * v_new. `torch.cat([cache, row])` copied the layer's whole
      cache twice per layer-step (K and V).
    - `attn`: "split" (above) or "sdpa" (the v3 concat + composite SDPA, for A/B).
    - `softmax32`: softmax in fp32 (True) or fp16.
    The capacity M (= cache rows = seq length) is a constructor argument, so one asset can
    carry several right-sized loops (the engine picks the smallest that fits and reruns
    the next one up when a pass ends at the limit without <|endoftext|>)."""

    def __init__(self, model, max_cache: int, eot: int, t_enc: int, prompt: int = 0,
                 attn: str = "split", softmax32: bool = True, xattn: str = "sdpa"):
        super().__init__(model, max_cache, eot, t_enc, prompt)
        self.attn, self.softmax32 = attn, softmax32
        # custom kernels are built outside the traced forward (one per layer: the layer
        # index and scale are baked into the source)
        self._kerns = [metal_attn_kernel(max_cache, self.D ** -0.5, li) for li in range(self.L)] \
            if attn == "metal" else []
        self.xattn = xattn
        self._xkerns = [metal_xattn_kernel(t_enc, self.D ** -0.5, li) for li in range(self.L)] \
            if self.xattn == "metal" else []
        self._xsplit = [metal_xattn_split(t_enc, self.D ** -0.5, li) for li in range(self.L)] \
            if self.xattn == "split" else []
        if self._xsplit:
            self.register_buffer("xa_grid", torch.tensor([256 * self.H * XSPLIT, 1, 1], dtype=torch.uint32))
            self.register_buffer("xa_tg", torch.tensor([256, 1, 1], dtype=torch.uint32))
            self.register_buffer("xa_ml", torch.tensor([1, self.H, XSPLIT, 2], dtype=torch.uint32))
            self.register_buffer("xa_acc", torch.tensor([1, self.H, XSPLIT, self.D], dtype=torch.uint32))
            self.register_buffer("xb_grid", torch.tensor([64 * self.H, 1, 1], dtype=torch.uint32))
            self.register_buffer("xb_tg", torch.tensor([64, 1, 1], dtype=torch.uint32))
        if self._xkerns:
            self.register_buffer("x_grid", torch.tensor([1024 * self.H, 1, 1], dtype=torch.uint32))
            self.register_buffer("x_tg", torch.tensor([1024, 1, 1], dtype=torch.uint32))
        if attn == "metal":
            assert max_cache < 256 and self.D == 64
            self.register_buffer("k_grid", torch.tensor([256 * self.H, 1, 1], dtype=torch.uint32))
            self.register_buffer("k_tg", torch.tensor([256, 1, 1], dtype=torch.uint32))
            self.register_buffer("k_shape", torch.tensor([1, self.H, 1, self.D], dtype=torch.uint32))

    def forward(self, seq0, nforced, limit, cross_k, cross_v):
        from torch._higher_order_ops.while_loop import while_loop

        L, H, D, M = self.L, self.H, self.D, self.M
        hidden, scale = H * D, D ** -0.5
        arange_m = self.arangeM

        def cond(i, stop, seq, kc, vc):
            return ((i < limit) & (stop == 0)).any()

        def self_attn(li, q, k, v, kc, vc, bias, mask, i=None):
            if self.attn == "metal":
                return self._kerns[li].torch_custom_op(q, kc, vc, k, v, i, self.k_grid, self.k_tg, self.k_shape)
            if self.attn == "sdpa":
                return F.scaled_dot_product_attention(q, torch.cat([kc[li:li + 1], k], dim=2),
                                                      torch.cat([vc[li:li + 1], v], dim=2), attn_mask=mask, scale=scale)
            q = q * scale
            s = torch.cat([torch.matmul(q, kc[li:li + 1].transpose(-1, -2)) + bias,
                           (q * k).sum(-1, keepdim=True)], dim=-1)                    # [1,H,1,M+1]
            p = torch.softmax(s.float() if self.softmax32 else s, dim=-1).to(q.dtype)
            return torch.matmul(p[..., :M], vc[li:li + 1]) + p[..., M:] * v

        def body(i, stop, seq, kc, vc):
            tok = torch.gather(seq, 0, i).to(torch.int64)
            x = self.embed(tok) + F.embedding(i.to(torch.int64), self.pos_table)          # [1,d]
            valid = (arange_m < i).view(1, 1, 1, M)
            bias = torch.where(valid, 0.0, -30000.0).to(KV_DTYPE)
            mask = torch.cat([valid, torch.ones(1, 1, 1, 1, dtype=torch.bool)], dim=-1) if self.attn == "sdpa" else None
            nks, nvs = [], []
            for li in range(L):
                qkv = self.qkv[li](self.ln1[li](x)).view(1, 3 * H, 1, D)
                q, k, v = qkv[:, :H], qkv[:, H:2 * H], qkv[:, 2 * H:]
                nks.append(k)
                nvs.append(v)
                o = self_attn(li, q, k, v, kc, vc, bias, mask, i)
                x = x + self.o[li](o.view(1, hidden))
                q = self.cq[li](self.ln2[li](x)).view(1, H, 1, D)
                if _EXPERIMENT == "nocross":
                    o = q
                elif self._xsplit:
                    ka, kb = self._xsplit[li]
                    ml, acc = ka.torch_custom_op(q, cross_k, cross_v, self.xa_grid, self.xa_tg, self.xa_ml, self.xa_acc)
                    o = kb.torch_custom_op(ml, acc, self.xb_grid, self.xb_tg, self.k_shape)
                elif self._xkerns:
                    o = self._xkerns[li].torch_custom_op(q, cross_k, cross_v, self.x_grid, self.x_tg, self.k_shape)
                else:
                    o = F.scaled_dot_product_attention(q, cross_k[li:li + 1], cross_v[li:li + 1], scale=scale)
                x = x + self.co[li](o.view(1, hidden))
                x = x + self.fc2[li](F.gelu(self.fc1[li](self.ln3[li](x))))
            nxt = self._greedy(x).to(torch.int32)
            idx = i.view(1, 1, 1, 1).expand(L, H, 1, D).to(torch.int64)
            kc = kc.scatter(2, idx, torch.cat(nks, 0))
            vc = vc.scatter(2, idx, torch.cat(nvs, 0))
            gen = (i + 1) >= nforced
            seq = torch.where(gen & (arange_m == i + 1), nxt, seq)
            return i + 1, (gen & (nxt == self.eot)).to(torch.int32), seq, kc, vc

        if self.prompt:
            P = self.prompt
            first, kc0, vc0 = self._prefill(seq0, cross_k, cross_v)
            gen = nforced <= P
            seq0 = torch.where(gen & (arange_m == P), first, seq0)
            init = (torch.full((1,), P, dtype=torch.int32), (gen & (first == self.eot)).to(torch.int32),
                    seq0, kc0, vc0)
        else:
            init = (torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), seq0,
                    torch.zeros(L, H, M, D, dtype=KV_DTYPE), torch.zeros(L, H, M, D, dtype=KV_DTYPE))
        i, _, seq, _, _ = while_loop(cond, body, init)
        return seq, i


def loop_example(m: WhisperDecodeLoop):
    cross = (m.L, m.H, m.t_enc, m.D)
    return (torch.zeros(m.M, dtype=torch.int32), torch.tensor([4], dtype=torch.int32),
            torch.tensor([m.M - 1], dtype=torch.int32),
            torch.zeros(cross, dtype=KV_DTYPE), torch.zeros(cross, dtype=KV_DTYPE))


LOOP_INPUTS = ["seq0", "nforced", "limit", "cross_k", "cross_v"]
LOOP_OUTPUTS = ["seq", "n"]
LOOP_LINEARS = ["qkv", "o", "cq", "co", "fc1", "fc2", "lm_head"]


def quantize_loop_int8_b32(loop: WhisperDecodeLoop, model, eot: int, t_enc: int,
                           keep: tuple[str, ...] = (), dtype=torch.int8) -> WhisperDecodeLoop:
    """coreai_opt cannot trace `while_loop`: quantize a one-step module built from the
    same checkpoint and graft its int8-b32 Linears into the loop module (except the
    groups named in `keep`, which stay fp16)."""
    step = WhisperDecodeK(model, 1, loop.M, eot, t_enc).eval().half()
    step = quantize_int8_b32(step, decode_example(step), dtype=dtype)
    for name in [n for n in LOOP_LINEARS if n not in keep]:
        setattr(loop, name, getattr(step, name))
    return loop


def quantize_loop_groups(loop: WhisperDecodeLoop, model, eot: int, t_enc: int, int4: tuple[str, ...]) -> WhisperDecodeLoop:
    """int8-b32 on every decoder Linear group except those in `int4` (int4-b32)."""
    import copy

    # a pristine copy first: the step modules share the checkpoint's Linears, which a
    # quantization pass parametrizes in place
    pristine = copy.deepcopy(model) if int4 else None
    loop = quantize_loop_int8_b32(loop, model, eot, t_enc)
    if int4:
        step = WhisperDecodeK(pristine, 1, loop.M, eot, t_enc).eval().half()
        step = quantize_int8_b32(step, decode_example(step), dtype=torch.int4)
        for name in int4:
            setattr(loop, name, getattr(step, name))
    return loop


def prefill_example(m: WhisperPrefillK):
    cross = (m.L, m.H, m.t_enc, m.D)
    return (torch.zeros(m.p, dtype=torch.int32), torch.zeros(cross, dtype=KV_DTYPE),
            torch.zeros(cross, dtype=KV_DTYPE))


PREFILL_INPUTS = ["toks", "cross_k", "cross_v"]


def quantize_int8_b32(module: nn.Module, example: tuple, block: int = 32, dtype=torch.int8) -> nn.Module:
    """int8 (or `dtype`=torch.int4) weights, one scale per `block` input channels, on
    every Linear (the token-embedding table and the convs stay float)."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    spec = QuantizationSpec(dtype=dtype, qscheme=QuantizationScheme.SYMMETRIC,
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


def encode_example(n_mels: int, frames: int):
    return (torch.zeros(1, n_mels, frames, dtype=torch.float32),)


def decode_example(m: WhisperDecodeK):
    cross = (m.L, m.H, m.t_enc, m.D)
    cache = (m.L, m.H, m.M, m.D)
    return (torch.zeros(m.k, dtype=torch.int32), torch.tensor([4], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.zeros(cross, dtype=KV_DTYPE), torch.zeros(cross, dtype=KV_DTYPE),
            torch.zeros(cache, dtype=KV_DTYPE), torch.zeros(cache, dtype=KV_DTYPE))


def add_fn(converter, module: nn.Module, example: tuple, name: str, inputs: list[str], outputs: list[str]):
    import coreai_torch

    converter.add_pytorch_module(
        module,
        export_fn=lambda m: torch.export.export(m, args=example).run_decompositions(coreai_torch.get_decomp_table()),
        input_names=inputs, output_names=outputs, entrypoint_name=name)


DECODE_INPUTS = ["toks", "nforced", "pos", "cross_k", "cross_v", "k_cache", "v_cache"]
DECODE_OUTPUTS = ["tokens", "new_k", "new_v"]
