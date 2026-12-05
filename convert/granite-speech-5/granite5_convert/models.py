"""torch.export-friendly wrappers for Granite Speech 5.0 2B (SALM).

Split (mirrors the runtime call sequence, same shape as Canary-Qwen / Qwen3-ASR):

  encode_<F>        : (audio [1, F*320] f32, length [1] i32)
                      -> audio_embeds [1, ceil(F/15)*3, 2048]
                      in-graph mel front-end (exact torchaudio MelSpectrogram via
                      framing-gather + DFT matmuls), 16-layer block-attention
                      conformer with mid-layer self-conditioning, 2-layer windowed
                      Q-Former projector + linear to the LLM width.
  embed_<N>         : token ids [1, N] i32 -> embeds [1, N, 2048] (raw table rows)
  prefill_g5_<L>    : (embeds [1, L, 2048], last_idx [1] i32)
                      -> (token [1] i32, k_out [40, 4, L, 128], v_out [...]) fp16 caches
  step_granite5     : (tok [1] i32, pos [1] i32) + k/v cache STATES -> token [1] i32

`length` (real, unpadded sample count) drives a padding mask so a fixed window is
PARITY-EXACT with the unpadded HF forward on every real frame:
  * attention keys past the real encoder length get an additive -1e4 (HF masks the
    tail of the last 200-frame block the same way);
  * the depthwise-conv input is zeroed past the real length (HF's conv zero-pads
    at the true sequence end);
  * encoder outputs past the real length are zeroed before the projector (HF
    zero-pads the encoder output up to a multiple of the 15-frame window).
The host splices only the first ceil(n_enc/15)*3 audio rows (n_enc =
(samples//160 + 1)//2) into the prompt and writes the stft reflect tail
(audio[S+k] = audio[S-2-k], k < 256) after the real samples so the last mel
frames see exactly what torch.stft(center=True) sees.

The LLM is dense Granite (granite-4.0-1b-base geometry): 40 layers, hidden 2048,
16 heads / 4 KV heads (GQA, expanded with 4-D repeat_interleave), YaRN rope
(cos/sin tables taken from the HF rotary module, attention_scaling included),
embedding_multiplier 12, attention_multiplier 1/128, residual_multiplier 0.22.
logits_scaling (÷8) is monotone, so the in-graph argmax skips it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 16000
HOP = 160
N_FFT = 512
WIN_LENGTH = 400
N_MELS = 80
SAMPLES_PER_FRAME = 2 * HOP  # one stacked 50 Hz encoder-input frame = 320 samples
BLOCK = 200                  # conformer block-attention context (frames)
MASK_NEG = -1.0e4            # fp16-safe additive "minus infinity"

MAX_SEQ = 768
# Decode cap per pass. Written to granite5.json as max_new_tokens; the Swift
# engine and the parity/reference checks all use this one value.
MAX_NEW_TOKENS = 360

# KV cache STORAGE dtype (state I/O boundary). fp16 lets the AR decoder land on
# the ANE (the runtime rejects fp32 MemRef states).
KV_CACHE_DTYPE = torch.float16
KV_CACHE_DTYPE_STR = "float16" if KV_CACHE_DTYPE == torch.float16 else "float32"


def audio_tokens(enc_frames: int, window: int = 15, downsample: int = 5) -> int:
    """Projector output rows for `enc_frames` encoder frames (HF: ceil/15 * 3)."""
    return math.ceil(enc_frames / window) * (window // downsample)


def enc_frames_for_samples(samples: int) -> int:
    """HF feature extractor: (samples//hop + 1) mel frames, odd one dropped, /2."""
    return (samples // HOP + 1) // 2


# ================================ mel front-end ===============================

def _mel_constants() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dft_real [512, 257], dft_imag [512, 257], fbanks [257, 80]) with the
    Hann window folded into the DFT matrices. Matches torchaudio
    MelSpectrogram(power=2, mel_scale='htk', norm=None) exactly."""
    import torchaudio

    window = torch.zeros(N_FFT, dtype=torch.float64)
    pad = (N_FFT - WIN_LENGTH) // 2  # torch.stft centers win_length in n_fft
    window[pad : pad + WIN_LENGTH] = torch.hann_window(WIN_LENGTH, periodic=True, dtype=torch.float64)

    n_freqs = N_FFT // 2 + 1
    j = torch.arange(N_FFT, dtype=torch.float64).unsqueeze(1)
    k = torch.arange(n_freqs, dtype=torch.float64).unsqueeze(0)
    ang = 2.0 * math.pi * j * k / N_FFT
    dft_real = (torch.cos(ang) * window.unsqueeze(1)).to(torch.float32)
    dft_imag = (-torch.sin(ang) * window.unsqueeze(1)).to(torch.float32)

    fb = torchaudio.functional.melscale_fbanks(
        n_freqs=n_freqs, f_min=0.0, f_max=SAMPLE_RATE / 2, n_mels=N_MELS,
        sample_rate=SAMPLE_RATE, norm=None, mel_scale="htk",
    ).to(torch.float32)  # [257, 80]
    return dft_real, dft_imag, fb


def _reflect_pad_indices(num_samples: int) -> torch.Tensor:
    """torch.stft center-mode reflect padding (n_fft//2 each side) as a gather."""
    half = N_FFT // 2
    idx = torch.empty(num_samples + N_FFT, dtype=torch.int64)
    for p in range(num_samples + N_FFT):
        s = p - half
        if s < 0:
            s = -s
        elif s >= num_samples:
            s = 2 * num_samples - 2 - s
        idx[p] = s
    return idx


class Granite5MelFrontEnd(nn.Module):
    """audio [1, F*320] -> features [1, F, 160] (stacked log-mel pairs).

    GraniteSpeechFeatureExtractor equivalence: mel power spectrum over 2F frames
    (2F+1 with center padding, odd last frame dropped), log10(clamp 1e-10), floor
    at global max - 8, /4 + 1, stack 2 frames.
    """

    def __init__(self, frames: int):
        super().__init__()
        self.frames = frames
        num_samples = frames * SAMPLES_PER_FRAME
        mel_t = 2 * frames
        dft_real, dft_imag, fb = _mel_constants()
        self.register_buffer("dft_real", dft_real)
        self.register_buffer("dft_imag", dft_imag)
        self.register_buffer("fbanks", fb)
        self.register_buffer("pad_idx", _reflect_pad_indices(num_samples))
        starts = torch.arange(mel_t, dtype=torch.int64) * HOP
        offs = torch.arange(N_FFT, dtype=torch.int64)
        self.register_buffer("frame_idx", (starts.unsqueeze(1) + offs.unsqueeze(0)).reshape(-1))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        mel_t = 2 * self.frames
        padded = audio[0].index_select(0, self.pad_idx)              # [S+512]
        frames = padded.index_select(0, self.frame_idx).view(mel_t, N_FFT)
        re = frames @ self.dft_real                                   # [2F, 257]
        im = frames @ self.dft_imag
        mel = (re * re + im * im) @ self.fbanks                       # [2F, 80]
        logmel = torch.log10(torch.clamp_min(mel, 1e-10))
        # global max as chained single-dim reductions (coreai_torch's amax needs dims)
        mx = logmel.amax(dim=1, keepdim=True).amax(dim=0, keepdim=True)
        logmel = torch.maximum(logmel, mx - 8.0) / 4.0 + 1.0
        return logmel.reshape(1, self.frames, 2 * N_MELS)             # [1, F, 160]


# ================================ conformer encoder ===========================

class Granite5EncoderForCoreAI(nn.Module):
    """(audio [1, F*320], length [1] i32) -> audio_embeds [1, ceil(F/15)*3, 2048]."""

    def __init__(self, model: nn.Module, frames: int):
        super().__init__()
        assert frames % BLOCK == 0, f"window {frames} must be a multiple of {BLOCK}"
        inner = model.model if hasattr(model, "model") else model
        self.frames = frames
        self.mel = Granite5MelFrontEnd(frames)
        self.encoder = inner.encoder
        self.projector = inner.projector
        cfg = inner.encoder.config
        self.n_heads = cfg.num_heads
        self.dim_head = cfg.dim_head
        self.scale = cfg.dim_head ** -0.5
        self.mid_layer = cfg.num_layers // 2
        self.nb = frames // BLOCK
        self.win = inner.projector.window_size                         # 15
        self.nq = inner.projector.num_queries                          # 3
        self.pblocks = math.ceil(frames / self.win)
        self.ppad = self.pblocks * self.win - frames
        self.out_rows = self.pblocks * self.nq
        # Shaw relative-position index table (constant)
        seq = torch.arange(BLOCK)
        dist = torch.clamp(seq.view(-1, 1) - seq.view(1, -1), -BLOCK, BLOCK) + cfg.max_pos_emb
        self.register_buffer("attention_dists", dist)
        self.register_buffer("frame_pos", torch.arange(frames, dtype=torch.int32).view(1, frames))

    # -- conformer pieces ----------------------------------------------------
    def _attn(self, attn, x, keymask):
        """Block attention with Shaw rel-pos; keymask [1, nb, 1, 1, 200] additive."""
        x = attn.pre_norm(x)
        nb, C, H, D = self.nb, BLOCK, self.n_heads, self.dim_head
        q = attn.to_q(x)
        k, v = attn.to_kv(x).chunk(2, dim=-1)
        q = q.reshape(nb, C, H, D).transpose(1, 2)                    # [nb,H,C,D]
        k = k.reshape(nb, C, H, D).transpose(1, 2)
        v = v.reshape(nb, C, H, D).transpose(1, 2)
        rel = attn.rel_pos_emb(self.attention_dists)                  # [C,C,D]
        # einsum("bhcd,crd->bhcr") as a c-batched matmul
        qc = q.permute(2, 0, 1, 3).reshape(C, nb * H, D)               # [C, nb*H, D]
        pos = torch.matmul(qc, rel.transpose(1, 2))                    # [C, nb*H, C]
        pos = pos.reshape(C, nb, H, C).permute(1, 2, 0, 3) * self.scale  # [nb,H,C,C]
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale + pos
        scores = scores + keymask
        probs = torch.softmax(scores, dim=-1)
        out = torch.matmul(probs, v)                                   # [nb,H,C,D]
        out = out.transpose(1, 2).reshape(1, nb * C, H * D)
        return attn.to_out(out)

    def _conv(self, conv, x, valid_ch):
        """Conformer conv module; valid_ch [1,1,F] bool zeroes the depthwise input."""
        h = conv.norm(x)
        h = conv.up_conv(h.permute(0, 2, 1))
        h = conv.glu(h)
        h = torch.where(valid_ch, h, torch.zeros_like(h))
        h = conv.depth_conv(h)
        h = conv.silu(conv.batch_norm(h))
        h = conv.down_conv(h).permute(0, 2, 1)
        return h

    def _qformer(self, enc):
        """Windowed Q-Former: enc [P, 15, 1024] -> [P, 3, 1024] (eval, no masks)."""
        qf = self.projector.qformer
        P = enc.shape[0]
        q = qf.layernorm(self.projector.query).expand(P, self.nq, -1)  # [P,3,1024]
        for layer in qf.encoder.layer:
            q = self._mha(layer.attention, q, q)
            q = self._mha(layer.crossattention, q, enc)
            inter = layer.intermediate_query(q)
            q = layer.output_query(inter, q)
        return q

    @staticmethod
    def _mha(block, x, kv):
        a = block.attention
        P, Tq, _ = x.shape
        Tk = kv.shape[1]
        H, D = a.num_attention_heads, a.attention_head_size
        q = a.query(x).view(P, Tq, H, D).transpose(1, 2)
        k = a.key(kv).view(P, Tk, H, D).transpose(1, 2)
        v = a.value(kv).view(P, Tk, H, D).transpose(1, 2)
        s = torch.matmul(q, k.transpose(-1, -2)) * a.scaling
        p = torch.softmax(s, dim=-1)
        o = torch.matmul(p, v).transpose(1, 2).reshape(P, Tq, H * D)
        return block.output(o, x)

    def forward(self, audio: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        feats = self.mel(audio)
        n_enc = torch.div(torch.div(length, HOP, rounding_mode="floor") + 1, 2, rounding_mode="floor")
        valid = self.frame_pos < n_enc.view(1, 1)                       # [1,F] bool
        keymask = torch.where(valid, 0.0, MASK_NEG).to(feats.dtype).view(1, self.nb, 1, 1, BLOCK)
        keymask = keymask.reshape(self.nb, 1, 1, BLOCK)                 # [nb,1,1,C]
        valid_ch = valid.view(1, 1, self.frames)

        h = enc.input_linear(feats)
        for idx, layer in enumerate(enc.layers, start=1):
            h = 0.5 * layer.ff1(h) + h
            h = self._attn(layer.attn, h, keymask) + h
            h = self._conv(layer.conv, h, valid_ch) + h
            h = 0.5 * layer.ff2(h) + h
            h = layer.post_norm(h)
            if idx == self.mid_layer:
                mid = enc.out(h)
                h = h + enc.out_mid(torch.softmax(mid, dim=-1))

        h = torch.where(valid.view(1, self.frames, 1), h, torch.zeros_like(h))
        if self.ppad:
            h = torch.cat([h, torch.zeros(1, self.ppad, h.shape[-1], dtype=h.dtype)], dim=1)
        blocks = h.view(self.pblocks, self.win, h.shape[-1])
        q = self._qformer(blocks)                                       # [P,3,1024]
        return self.projector.linear(q.reshape(1, self.out_rows, q.shape[-1]))


# ================================ Granite LLM (SALM) ==========================

def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    v = x.float()
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    return (v * weight.float()).to(x.dtype)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return x * cos + torch.cat((-x2, x1), dim=-1) * sin


def _parts(model: nn.Module):
    """(GraniteModel, lm_head, text_config) from GraniteSpeechForConditionalGeneration."""
    inner = model.model if hasattr(model, "model") else model
    return inner.language_model, model.lm_head, model.config.text_config


class _GraniteCore(nn.Module):
    """Config scalars, YaRN rope tables (from the HF rotary module), layer refs."""

    def __init__(self, model: nn.Module):
        super().__init__()
        lm, head, cfg = _parts(model)
        self.lm = lm
        self.lm_head = head
        self.n_layers = cfg.num_hidden_layers
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.hidden = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.attn_mult = float(cfg.attention_multiplier)
        self.res_mult = float(cfg.residual_multiplier)
        self.emb_mult = float(cfg.embedding_multiplier)
        with torch.no_grad():
            pos = torch.arange(MAX_SEQ).unsqueeze(0)
            cos, sin = lm.rotary_emb(torch.zeros(1, dtype=torch.float32), pos)
        self.register_buffer("rope_cos", cos[0].float().clone())      # [MAX_SEQ, D]
        self.register_buffer("rope_sin", sin[0].float().clone())

    def qkv(self, layer, x, cos, sin):
        a = layer.self_attn
        T = x.shape[1]
        q = a.q_proj(x).view(1, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = a.k_proj(x).view(1, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = a.v_proj(x).view(1, T, self.n_kv, self.head_dim).transpose(1, 2)
        return _rope(q, cos, sin), _rope(k, cos, sin), v

    def attend(self, layer, q, k, v, mask):
        rep = self.n_heads // self.n_kv
        T = q.shape[2]
        kr = k.repeat_interleave(rep, dim=1)
        vr = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, kr.transpose(-1, -2)) * self.attn_mult + mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(probs, vr).transpose(1, 2).reshape(1, T, self.n_heads * self.head_dim)
        return layer.self_attn.o_proj(out.float())

    def mlp(self, layer, x):
        m = layer.mlp
        return m.down_proj(F.silu(m.gate_proj(x)) * m.up_proj(x))


class GraniteEmbedForCoreAI(nn.Module):
    """ids [1,N] i32 -> raw embeds [1,N,hidden] (x12 is applied inside prefill)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        lm, _, _ = _parts(model)
        self.embed = lm.embed_tokens

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed(ids.to(torch.int64))


class GraniteStepForCoreAI(nn.Module):
    """One AR step: token at position pos; one-hot cache write; mask idx<=pos."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.core = _GraniteCore(model)
        c = self.core
        self.embed = c.lm.embed_tokens
        shape = (c.n_layers, 1, c.n_kv, MAX_SEQ, c.head_dim)
        self.register_buffer("k_cache", torch.zeros(shape, dtype=KV_CACHE_DTYPE))
        self.register_buffer("v_cache", torch.zeros(shape, dtype=KV_CACHE_DTYPE))
        self.register_buffer("arangeS", torch.arange(MAX_SEQ, dtype=torch.int32))

    def forward(self, tok: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        c = self.core
        p = pos.to(torch.int64).reshape(1)
        x = self.embed(tok.to(torch.int64)).view(1, 1, c.hidden) * c.emb_mult
        cos = F.embedding(p, c.rope_cos)
        sin = F.embedding(p, c.rope_sin)
        onehot = (self.arangeS == pos.reshape(1)).to(KV_CACHE_DTYPE).view(1, 1, MAX_SEQ, 1)
        inv = (1 - onehot)[0]
        keymask = torch.where(
            self.arangeS.view(1, 1, 1, MAX_SEQ) <= pos.reshape(1, 1, 1, 1),
            torch.zeros(1, dtype=x.dtype),
            torch.full((1,), MASK_NEG, dtype=x.dtype),
        )
        for li, layer in enumerate(c.lm.layers):
            h = _rms_norm(x, layer.input_layernorm.weight, c.eps)
            q, k, v = c.qkv(layer, h, cos, sin)
            k = k.to(KV_CACHE_DTYPE)
            v = v.to(KV_CACHE_DTYPE)
            self.k_cache[li] = self.k_cache[li] * inv + (k * onehot)[0]
            self.v_cache[li] = self.v_cache[li] * inv + (v * onehot)[0]
            att = c.attend(layer, q.to(KV_CACHE_DTYPE), self.k_cache[li], self.v_cache[li], keymask)
            x = x + att * c.res_mult
            h = _rms_norm(x, layer.post_attention_layernorm.weight, c.eps)
            x = x + c.mlp(layer, h) * c.res_mult
        x = _rms_norm(x, c.lm.norm.weight, c.eps)
        logits = c.lm_head(x.squeeze(1))
        return torch.argmax(logits, dim=-1).to(torch.int32)


class GranitePrefillForCoreAI(nn.Module):
    """Caches as PLAIN OUTPUTS (no states): the host threads them to the step."""

    def __init__(self, model: nn.Module, seq_len: int):
        super().__init__()
        self.core = _GraniteCore(model)
        self.seq_len = seq_len
        causal = torch.full((seq_len, seq_len), MASK_NEG)
        self.register_buffer("causal_mask", torch.triu(causal, diagonal=1).view(1, 1, seq_len, seq_len))

    def forward(self, embeds: torch.Tensor, last_idx: torch.Tensor):
        c = self.core
        L = self.seq_len
        cos = c.rope_cos[:L]
        sin = c.rope_sin[:L]
        x = embeds * c.emb_mult
        new_k, new_v = [], []
        for layer in c.lm.layers:
            h = _rms_norm(x, layer.input_layernorm.weight, c.eps)
            q, k, v = c.qkv(layer, h, cos, sin)
            new_k.append(k)
            new_v.append(v)
            x = x + c.attend(layer, q, k, v, self.causal_mask) * c.res_mult
            h = _rms_norm(x, layer.post_attention_layernorm.weight, c.eps)
            x = x + c.mlp(layer, h) * c.res_mult
        x = _rms_norm(x, c.lm.norm.weight, c.eps)
        onehot = (torch.arange(L, dtype=torch.int32) == last_idx.reshape(1)).to(x.dtype)
        last = torch.matmul(onehot.view(1, 1, L), x).squeeze(1)
        tok = torch.argmax(c.lm_head(last), dim=-1).to(torch.int32)
        k_out = torch.cat(new_k, dim=0).to(KV_CACHE_DTYPE)
        v_out = torch.cat(new_v, dim=0).to(KV_CACHE_DTYPE)
        return tok, k_out, v_out
