"""PyTorch nn.Module wrappers for Parakeet TDT 0.6B → Core AI.

Differs from the Nemotron wrappers in two ways:
  1. The encoder is FULL-CONTEXT (no streaming caches) — so the wrapper has no
     register_buffer cache state and calls the plain `forward(audio_signal, length)`.
  2. The joint is TDT: its output is [B, T, U, vocab+1 + num_durations] — token
     logits (8193) followed by duration logits (5). The Swift TDT decoder splits
     them and advances the encoder time index by the predicted duration.

Shapes (Parakeet TDT 0.6B, probed from the loaded model):
  encoder(audio_signal=[1,128,T], length=[1])     -> enc_out [1, 1024, T_out]
  prediction.predict(y=[1,1] int32, [h,c])        -> pred_emb [1, 1, 640]
  joint.joint(enc=[1,1,1024], pred=[1,1,640])      -> logits [1, 1, 1, 8198]
                                                       (8193 token + 5 duration)
"""

from __future__ import annotations

import torch
from torch import nn


class ParakeetEncoderForCoreAI(nn.Module):
    """Full-context FastConformer encoder — no streaming caches."""

    def __init__(self, nemo_encoder: nn.Module, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.inner = nemo_encoder if dtype is None else nemo_encoder.to(dtype)
        self.dtype = dtype

    def forward(self, mel: torch.Tensor, mel_length: torch.Tensor) -> torch.Tensor:
        # Full-context forward: no cache tensors. Returns (encoded, encoded_len);
        # encoded is channels-second [B, d_model, T_out].
        if self.dtype is not None:
            mel = mel.to(self.dtype)
        encoded, _enc_len = self.inner(audio_signal=mel, length=mel_length)
        if self.dtype is not None:
            encoded = encoded.float()
        # Transpose to channels-last [B, T_out, d_model] so the Swift decoder can
        # iterate t over shape[1] (same convention as the Nemotron path).
        return encoded.transpose(1, 2).contiguous()


class ParakeetPredictionForCoreAI(nn.Module):
    """Single-step RNN-T prediction LSTM (identical shape to Nemotron's)."""

    def __init__(
        self,
        nemo_prediction: nn.Module,
        pred_hidden: int = 640,
        n_lstm_layers: int = 2,
    ) -> None:
        super().__init__()
        self.inner = nemo_prediction
        self.register_buffer(
            "lstm_h", torch.zeros(n_lstm_layers, 1, pred_hidden, dtype=torch.float32)
        )
        self.register_buffer(
            "lstm_c", torch.zeros(n_lstm_layers, 1, pred_hidden, dtype=torch.float32)
        )

    def forward(self, prev_token: torch.Tensor) -> torch.Tensor:
        if prev_token.dim() == 1:
            prev_token = prev_token.unsqueeze(0)
        pred_emb, new_state = self.inner.predict(
            prev_token, [self.lstm_h, self.lstm_c], False, 1
        )
        self.lstm_h.copy_(new_state[0])
        self.lstm_c.copy_(new_state[1])
        return pred_emb


class ParakeetJoinerForCoreAI(nn.Module):
    """TDT joint — output includes the 5 duration logits after the token logits."""

    def __init__(self, nemo_joiner: nn.Module) -> None:
        super().__init__()
        self.inner = nemo_joiner

    def forward(self, enc_step: torch.Tensor, pred_emb: torch.Tensor) -> torch.Tensor:
        # joint(f, g) -> [B, T, U, vocab+1+num_durations]. The TDT joint already
        # concatenates the duration logits; the Swift decoder splits them.
        return self.inner.joint(enc_step, pred_emb)


class ParakeetEncProjectorForCoreAI(nn.Module):
    """`joint.project_encoder` over the whole clip ONCE (`project_enc`).

    The plain `join` recomputes enc_proj(f_t) inside every call although f_t is
    fixed after encode — roughly half the per-step joint FLOPs. Traced at the
    ladder's LARGEST T_out (125 enc frames); the host zero-pads shorter clips'
    enc_out and slices the projection back down.
    """

    def __init__(self, nemo_joiner: nn.Module) -> None:
        super().__init__()
        self.inner = nemo_joiner

    def forward(self, enc_out: torch.Tensor) -> torch.Tensor:  # [1, 125, 1024]
        return self.inner.project_encoder(enc_out)             # [1, 125, 640]


class ParakeetJoinFusedForCoreAI(nn.Module):
    """Pre-projected join + BOTH argmaxes in-graph (`join_fused`).

    (enc_proj_t [1,1,640], pred_emb [1,1,640]) -> (token [1] i32, dur [1] i32).
    Replaces the [1,1,1,8198] logits readback + host argmax with two scalars;
    NeMo equivalence: joint(f,g) == joint_after_projection(project_encoder(f),
    project_prednet(g)).
    """

    def __init__(
        self,
        nemo_joiner: nn.Module,
        token_logits: int = 8193,
        durations: tuple[int, ...] = (0, 1, 2, 3, 4),
    ) -> None:
        super().__init__()
        self.inner = nemo_joiner
        self.token_logits = token_logits
        self.register_buffer("dur_values", torch.tensor(durations, dtype=torch.int32))

    def forward(self, enc_proj_t: torch.Tensor, pred_emb: torch.Tensor):
        g = self.inner.project_prednet(pred_emb)
        logits = self.inner.joint_after_projection(enc_proj_t, g)  # [1,1,1,8198]
        flat = logits.reshape(-1)
        tok = torch.argmax(flat[: self.token_logits]).to(torch.int32).reshape(1)
        dur_idx = torch.argmax(flat[self.token_logits :]).reshape(1)
        dur = self.dur_values[dur_idx].reshape(1)
        return tok, dur


class FastConformerConv(nn.Module):
    """Drop-in for NeMo's `ConformerConvolution` (full context, eval) that keeps
    the time-major layout for the pointwise convs: they become Linears — which
    int8-b32 can quantize (an int8 Conv1d fails to specialize on the GPU) — and
    the BatchNorm is folded into the depthwise conv. Same math."""

    def __init__(self, conv: nn.Module) -> None:
        super().__init__()
        assert conv.norm_type == "batch_norm", conv.norm_type
        pw1, pw2, dw, bn = conv.pointwise_conv1, conv.pointwise_conv2, conv.depthwise_conv, conv.batch_norm
        self.lin1 = nn.Linear(pw1.in_channels, pw1.out_channels, bias=pw1.bias is not None)
        self.lin1.weight.data.copy_(pw1.weight.detach()[:, :, 0])
        if pw1.bias is not None:
            self.lin1.bias.data.copy_(pw1.bias.detach())
        self.lin2 = nn.Linear(pw2.in_channels, pw2.out_channels, bias=pw2.bias is not None)
        self.lin2.weight.data.copy_(pw2.weight.detach()[:, :, 0])
        if pw2.bias is not None:
            self.lin2.bias.data.copy_(pw2.bias.detach())
        assert dw._left_padding == dw._right_padding, "full-context (symmetric) depthwise conv expected"
        s = bn.weight.detach() / torch.sqrt(bn.running_var + bn.eps)
        self.dw = nn.Conv1d(dw.in_channels, dw.out_channels, dw.kernel_size[0],
                            padding=dw._left_padding, groups=dw.groups, bias=True)
        self.dw.weight.data.copy_(dw.weight.detach() * s.view(-1, 1, 1))
        b = dw.bias.detach() if dw.bias is not None else torch.zeros(dw.out_channels)
        self.dw.bias.data.copy_((b - bn.running_mean) * s + bn.bias.detach())

    def forward(self, x, pad_mask=None, cache=None):        # x [B, T, C]
        assert cache is None
        x = nn.functional.glu(self.lin1(x), dim=-1)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        x = nn.functional.silu(self.dw(x.transpose(1, 2))).transpose(1, 2)
        return self.lin2(x)


def use_fast_conv(encoder: nn.Module) -> int:
    """Swap every Conformer layer's conv module for `FastConformerConv` (in place)."""
    n = 0
    for layer in encoder.layers:
        layer.conv = FastConformerConv(layer.conv).eval()
        n += 1
    return n



class FastRelPosAttention(nn.Module):
    """Drop-in for NeMo's `RelPositionMultiHeadAttention` (full context, eval):
    one fused q/k/v Linear and `F.scaled_dot_product_attention` (Core AI's
    composite SDPA) with the Transformer-XL position term as its additive mask.

    The position projection `linear_pos(pos_emb)` is precomputed ONCE for the
    largest window (`p_full`, [1, H, 2·T_max-1, D]) and sliced per window: a
    window of T frames uses rows T_max-T .. T_max+T-2 (NeMo's centered slice of
    its position table). Computed in-graph, those projections made Core AI's
    first specialization peak at ~0.35 GB of transient memory per layer per
    window (v2, 9 windows: ~55 GB). Same math."""

    def __init__(self, att: nn.Module, pos_full: torch.Tensor) -> None:
        super().__init__()
        self.h, self.d_k = att.h, att.d_k
        d = self.h * self.d_k
        w = torch.cat([att.linear_q.weight, att.linear_k.weight, att.linear_v.weight]).detach()
        self.qkv = nn.Linear(d, 3 * d, bias=att.linear_q.bias is not None)
        self.qkv.weight.data.copy_(w)
        if att.linear_q.bias is not None:
            self.qkv.bias.data.copy_(torch.cat([att.linear_q.bias, att.linear_k.bias, att.linear_v.bias]).detach())
        self.linear_out = att.linear_out
        self.register_buffer("bias_u", att.pos_bias_u.detach().clone().view(1, self.h, 1, self.d_k))
        self.register_buffer("bias_v", att.pos_bias_v.detach().clone().view(1, self.h, 1, self.d_k))
        with torch.no_grad():
            p = att.linear_pos(pos_full).view(1, -1, self.h, self.d_k).transpose(1, 2).contiguous()
        self.register_buffer("p_full", p)                                  # [1,H,2Tmax-1,D]
        self.t_max = (p.shape[2] + 1) // 2

    def forward(self, query, key=None, value=None, mask=None, pos_emb=None, cache=None, pad_mask=None):
        assert cache is None
        B, T, _ = query.shape
        H, D = self.h, self.d_k
        qkv = self.qkv(query).view(B, T, 3 * H, D).transpose(1, 2)        # [B,3H,T,D]
        q, k, v = qkv[:, :H], qkv[:, H:2 * H], qkv[:, 2 * H:]
        p = self.p_full[:, :, self.t_max - T:self.t_max + T - 1]           # [1,H,2T-1,D]
        bd = torch.matmul(q + self.bias_v, p.transpose(-2, -1))            # [B,H,T,2T-1]
        # NeMo rel_shift: row i keeps columns T-1-i .. 2T-2-i
        bd = nn.functional.pad(bd, (1, 0)).view(B, H, -1, T)[:, :, 1:].reshape(B, H, T, -1)[..., :T]
        scale = D ** -0.5
        m = bd * scale
        if mask is not None:   # NeMo: True = masked (padded key or query; padded rows never leak)
            m = m.masked_fill(mask.unsqueeze(1), -10000.0)
        o = nn.functional.scaled_dot_product_attention(q + self.bias_u, k, v, attn_mask=m, scale=scale)
        return self.linear_out(o.transpose(1, 2).reshape(B, T, H * D))


def use_fast_graph(encoder: nn.Module, max_mel_frames: int) -> int:
    """Fast conv + fast attention for every Conformer layer (in place), with
    the position projections precomputed for the largest window."""
    import math

    t_max = max_mel_frames
    for _ in range(int(math.log2(encoder.subsampling_factor))):
        t_max = (t_max - 1) // 2 + 1                     # k3/s2/p1 convs
    pe = encoder.pos_enc.pe
    c = pe.size(1) // 2 + 1                             # NeMo RelPositionalEncoding centre
    pos_full = pe[:, c - t_max:c + t_max - 1]
    n = 0
    for layer in encoder.layers:
        layer.conv = FastConformerConv(layer.conv).eval()
        layer.self_attn = FastRelPosAttention(layer.self_attn, pos_full).eval()
        n += 1
    return n
