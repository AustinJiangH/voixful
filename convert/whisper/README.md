# convert/whisper — OpenAI Whisper → Core AI `.aimodel`

Converts **OpenAI Whisper** (default `openai/whisper-base`) into a Core AI
`.aimodel`. Whisper is an **attention encoder-decoder (AED)** — the same shape as
Cohere Transcribe — so this pipeline mirrors `convert/cohere-transcribe/`.

## Why this model

- The most widely-deployed open ASR family; a good coverage anchor.
- **AED**, like Cohere: cross-attention encoder-decoder, autoregressive greedy
  decode with an EOT stop, byte-level BPE detokenization.
- Whisper-specific bring-up work that the Cohere path didn't need:
  - a **fixed 30 s** input (always pad/trim → 3000 log-mel frames → 1500 encoder
    frames), so the single-pass window is inherently 30 s;
  - Whisper's own **log-mel** front-end (log10 + global `(x+4)/4`, no
    pre-emphasis; `n_fft=400`); and
  - a **byte-level BPE** (GPT-2/tiktoken) tokenizer — NOT SentencePiece.

## Architecture (whisper-base; read from `model.config` at convert time)

| | value |
|---|---|
| Encoder | conv1/conv2 frontend + transformer, full-context |
| Encoder input | mel `[1, n_mels, 3000]` = fixed **30 s** window (160 hop / 16 kHz) |
| `n_mels` | **80** (tiny/base/small/medium/large-v1/v2) · **128** (large-v3) |
| Encoder output | `[1, 1500, d]` (3000 mel frames / 2 conv-stride subsample) |
| Decoder | autoregressive transformer, self-attn (causal) + cross-attn |
| Vocab | 51,865 (multilingual) — byte-level BPE |
| Special prime | `<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|>` → text → `<|endoftext|>` |

## `.aimodel` entrypoints

The decode entrypoint is deliberately named **`whisper_decode`** (not Cohere's
`decode_step*`) so `ModelBackend.classify` distinguishes Whisper from Cohere; the
Swift rule is checked BEFORE the generic `decode_*` rule.

```
whisper_encode(input_features[1, n_mels, 3000] fp32)
    -> encoder_hidden_states[1, 1500, d]

whisper_decode(                              # external self-attn cache, STATELESS
    input_id[1,1] i32, position_id[1,1] i32,
    encoder_hidden_states[1, 1500, d] fp32,
    self_attention_mask[1,1,1,M] fp32,       # causal mask; M = --max-decode-tokens (224)
    k_cache[L,1,H,M,D], v_cache[L,1,H,M,D]
) -> logits[1,1,vocab], k_cache_out, v_cache_out
```

Both functions are stateless (external cache threaded in/out; cross-attention K/V
recomputed each step; no cross-attention mask, since the full 30 s window means
every encoder frame is valid). Attention is spelled out manually — the Cohere
pipeline found `coreai_torch` mis-converts `F.scaled_dot_product_attention`.

## v2 graphs (`--graph v2`, `whisper_convert/fast.py`)

```sh
python -m whisper_convert.convert --model-id openai/whisper-large-v3-turbo --graph v2 \
    --dec-quantize int8-b32 --output ~/repos/voixful-models/2026-12/whisper-large-v3-turbo-v2.aimodel
```

Toolchain: coreai-torch 0.4.4, coreai-core 1.0.0, coreai-opt 0.5.0, torch 2.13,
transformers 4.57. Three functions replace the pair above:

- `whisper_encode_kv(input_features) -> cross_k, cross_v [L,H,1500,D] f16`: the encoder
  plus every decoder layer's cross-attention K/V, once per pass (one fused Linear).
- `whisper_decode_k8(toks[8], nforced, pos, cross_k, cross_v, k_cache, v_cache [L,H,224,D] f16)
  -> tokens[8], new_k, new_v`: 8 greedy steps per dispatch with the 0.x engine's rule
  in-graph (best text token unless `<|endoftext|>` scores at least as high); caches are
  read-only inputs, the 8 new rows come back and the host copies them in.
- `whisper_prefill_p<P>k8(toks[P], cross_k, cross_v)`: the forced prompt (P = 4, or 2 for
  `.en`) in one parallel pass plus 8 steps.

Fused q/k/v, `F.scaled_dot_product_attention` (composite SDPA), fp16 activations;
`--dec-quantize int8-b32` puts int8 weights (one scale per 32 input channels) on the
decoder Linears incl. a separate copy of the tied output projection.
`whisper_convert.reference` is the parity reference: transformers fp32 greedy with the
engine's prompt and stop rule. `WhisperEngine.transcribe(audio:language:)` primes an
explicit language (the transcriber path keeps `<|en|>`).

Measured (M5 Pro, GPU, warm median of 10 after 2; FLEURS en_us rows 110 / 300 = 10.0 /
25.7 s; mlx-whisper 0.4.3, mlx-community 4-bit, `without_timestamps=True`, same session).
Parity: text-identical to the reference on 49 clips (23 English incl. `fixtures/sample.wav`
+ 26 in 13 other languages, prompted with their language; `.en`: the 23 English clips).

| model | 0.x palette4 | v2 | MLX | v2 parity (0.x) | size v2 (0.x) | peak footprint v2 (0.x) |
|---|---|---|---|---|---|---|
| base | 135 / 201 ms | 40.6 / 56.5 | **31.3 / 48.5** | 48/49 (5/49) | 140 MB (212) | 0.31 GB (0.34) |
| base.en | 123 / 201 | 40.6 / 65.1 | **28.1 / 46.7** | 22/23 (9/23) | 140 MB (223) | 0.31 GB (0.37) |
| small (int8 dec) | 415 / 674 | **66.1** / 112.9 | 70.2 / **101.1** | 43/49 (25/49) | 415 MB (633) | 0.53 GB (0.88) |
| large-v3-turbo (int8 dec) | 662 / 872 | **124.8 / 156.4** | 155.3 / 177.2 | 47/49 (21/49) | 1530 MB (970) | 0.44 GB (0.66) |
| medium (int8 dec) | 1483 / 2550 | **163.9** / 313.0 | 167.9 / **254.2** | 47/49 (28/49) | 1200 MB (1897) | 1.04 GB (1.93) |
| large-v3 (int8 dec) | 2826 / 4862 | **288.6** / 470.3 | 296.6 / **420.0** | 45/49 (32/49) | 2360 MB (3773) | 1.58 GB (3.14) |

Only large-v3-turbo is at or below MLX on both clips; it is the only v2 Whisper in
`models.json`. Where the rest of the time goes (measured): the decoder is bound by CPU
encoding of GPU work, ~9 µs per op. A `whisper_decode_k8` dispatch of base costs 8.3 ms
(1.04 ms per step; process CPU time ≈ wall time) whether the weights are fp16 or int8, the
cross K/V inputs come from the host or stay on the device, or dispatches are chained with
`encode(to: ComputeStream)` (7.7–8.0 ms). Removing attention, FFN and the output head
still leaves 4.2 ms of norms, projections and adds. Per decoder layer-step: base 0.17 ms,
small 0.16 ms (int8), medium 0.19 ms, large-v3 0.23 ms; mlx-whisper ≈ 0.13–0.16 ms. The
encoders are faster than MLX's (base 4.9 vs 7.9 ms, small 16 vs 25 ms; large 98 ms), so
short clips win and the 25.7 s clip (~50 decode steps + up to 7 steps of overrun past
EOT) loses. Tried without gain: K = 4 / 16, composite `rms_norm` for LayerNorm, manual
attention instead of SDPA (slower), a single-argmax greedy rule, `MPSGRAPH_*` /
`COREAI_FAST_KERNELS` switches.

## Self-contained asset

`convert.py` writes two files INSIDE the `.aimodel` dir so the runtime needs no
sidecars:

- **`tokens.txt`** — the byte-level BPE vocab, one token per line (line index ==
  id), in GPT-2 byte↔unicode form. The Swift `WhisperTokenizer` reverses that
  mapping to raw bytes and UTF-8 decodes.
- **`whisper.json`** — architecture constants (n_mels, mel_frames, T_enc, d, n_layer,
  n_head, vocab) + special token ids (sot/eot/transcribe/notimestamps + a
  language→id map). The engine reads all traced shapes from here, so a size swap
  (base → small → large-v3) needs no Swift change.

## Setup

Standalone, like the other convert dirs — `uv` + Python 3.12 + the pre-release
Apple `coreai` wheels:

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .                      # pulls the pre-release coreai wheels
uv pip install "pydantic>=2.6,<2.10"     # required for the --quantize path
```

Whisper is **not gated** — no `huggingface-cli login` needed.

## Convert

```sh
python -m whisper_convert.convert --model-id openai/whisper-base --output whisper-base.aimodel
python -m whisper_convert.convert --model-id openai/whisper-tiny --quantize palette4 --output whisper-tiny-palette4.aimodel
```

Then run it through the CLI (backend auto-detected from `whisper_decode`):

```sh
voixful transcribe clip.wav --model whisper-base.aimodel
```

`--quantize {none,palette4,palette6}` palettizes the encoder (the RAM/latency win;
see `../README.md`).

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from the upstream Whisper checkpoint
  (`openai/whisper-*`, MIT); retain its license + attribution when redistributing.
