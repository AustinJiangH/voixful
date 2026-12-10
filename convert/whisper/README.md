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

## v3 graph: the whole decode in one dispatch (`--graph v3`)

```sh
python -m whisper_convert.convert --model-id openai/whisper-base --graph v3 \
    --dec-quantize int8-b32 --output ~/repos/voixful-models/2026-12/whisper-base-v2.aimodel
```

Two functions: `whisper_encode_kv` (as in v2) and

- `whisper_decode_loop(seq0[M], nforced, limit, cross_k, cross_v) -> seq[M], n`: the forced
  prompt in one parallel pass, then the greedy decode as a torch `while_loop`
  (-> `coreai.while_`) that runs until `<|endoftext|>` or position M - 1. The GPU delegate
  encodes the loop body once and iterates it on the device: process CPU time per pass is
  ~5 ms for base whatever the token count (v2: CPU time = wall time, ~1 ms per step), and no
  step runs past end-of-text. The self-attention cache [L,H,M,D] f16 is a loop-carried value.
  Same prompt and greedy rule as v2 (`WhisperEngine.decodeLoop`; the engine prefers this path
  when both functions exist).

Converter notes: coreai-opt cannot trace `while_loop`, so `--dec-quantize` quantizes a
one-step module built from the same checkpoint and grafts its Linears into the loop module
(`quantize_loop_int8_b32`; `--dec-int4 <groups>` grafts int4-b32 groups from a pristine copy).
coreai-torch 0.4.4's `convert_branch_subgraph` does not unpack multi-result lowerings
(LayerNorm) inside loop bodies, and looks nested cond/while subgraphs up on the top-level
module; `fast._patch_branch_conversion` fixes both at convert time.

Measured (same method as above, idle GPU, 2026-12-09; MLX re-measured in the same session;
the v2 column was re-measured for base / base.en / turbo, the other v2 numbers are the table above):

| model | v2 (K = 8) | v3 loop | MLX | v3 parity | shipped |
|---|---|---|---|---|---|
| base (int8 dec) | 32.0 / 56.4 | **25.3 / 39.2** | 31.1 / 46.1 | 43/49 (0.x: 14/49) | yes, `whisper-base-v2.aimodel` (147 MB, 0.26 GB) |
| base.en (int8 dec) | 40.3 / 64.4 | **26.8 / 43.4** | 28.0 / 46.6 | 19/23 (0.x: 11/23) | yes, `whisper-base.en-v2.aimodel` (147 MB, 0.26 GB) |
| small (int8 dec) | 66.1 / 112.9 | 65.4 / 101.4 | 70.3 / 101.3 | 47/49 | no (0.1 ms over on 25.7 s) |
| small (int4-b32 dec) | | 61.4 / 99.1 | | 12/49 | no (accuracy) |
| small (int4 except lm_head) | | 62.8 / 100.4 | 70.0 / 101.0 | 30/49 | no (accuracy) |
| medium (int8 dec) | 163.9 / 313.0 | 166.8 / 275.4 | 167.9 / 253.3 | | no |
| medium (int4-b32 dec) | | 157.1 / 260.4 | | | no |
| large-v3 (int8 dec) | 288.6 / 470.3 | 293.0 / 486.3 | 295.6 / 418.0 | | no |
| large-v3 (int4-b32 dec) | | 271.3 / 430.3 | | | no |
| large-v3-turbo (int8 dec) | 122.6 / 153.3 | 121.5 / 149.5 | | | v2 kept |

Where the loop stops helping: once encoding is gone the decoder is GPU-bound at
~0.09 ms (base, int8), 0.15 (small), 0.19 (medium) and 0.21–0.23 ms (large-v3) per decoder
layer-step — serial small kernels, not bandwidth (large-v3 int8 reads ~0.9 GB per step in
7.5 ms). mlx-whisper's 4-bit large-v3 runs ~5.1 ms per step against our 6.7 (int4) / 7.5
(int8). Our encoders stay faster (large-v3 98 ms; MLX's fixed cost is ~170 ms), so the
10 s clip wins and the 25.7 s clip loses. Tried without gain: per-layer loop-carried caches
with the new row scattered first (no concat; 329 vs 326 ms for 48 large-v3 steps), an
in-loop `torch.cond` that attends over 64 cache rows while i < 64 (324 vs 326 ms),
int8 encoder (small: 16.6 vs 16.1 ms), fp16 lm_head with int8 layers (base: 22/23 English
parity, +4 ms).

## v4 graph: the loop with custom Metal attention (`--graph v4`) — Small, Medium, Large v3

```sh
python -m whisper_convert.convert --model-id openai/whisper-medium --graph v4 --attn metal --xattn split \
    --dec-quantize int8-b32 --output ~/repos/voixful-models/2026-12/whisper-medium-v2.aimodel
```

Same two functions and engine path as v3 (`whisper_encode_kv` + `whisper_decode_loop`, M = 224);
the loop step is cheaper:

- `--attn metal`: the self-attention of a step is ONE custom Metal kernel per layer
  (`coreai_torch.TorchMetalKernel`, `fast.metal_attn_kernel`): one 256-thread threadgroup per head
  reads the layer's valid cache rows straight out of the loop-carried [L, H, M, D] cache plus the
  step's own new row, softmax, weighted sum. v3 concatenated the layer's cache with the new row
  (two whole-cache copies per layer-step) before the SDPA composite.
- `--xattn split`: cross-attention over the 1500 encoder frames as two kernels per layer
  (`fast.metal_xattn_split`): 8 key chunks per head in parallel (max, sum, unnormalized output per
  chunk), then a combine. The SDPA composite here cost ~60 us per layer-step on Medium; a single
  1024-thread threadgroup per head (`--xattn metal`) was faster than SDPA on Medium/Large but slower
  on Small (12 heads = 12 threadgroups).
- Custom kernels in a `while_loop` body: the kernel objects must be created outside the traced
  forward (in `__init__`), and the dispatch-size tensors passed as module buffers to
  `kernel.torch_custom_op(...)` (calling the kernel inside the body fails functionalization:
  "Attempting to use FunctionalTensor on its own"). Metal 4 `tensor` element access is
  innermost-first: a torch `[l, h, m, d]` tensor is read as `t[d, m, h, l]`.
- `--caps 64` (not used by the shipped assets) adds `whisper_decode_loop_m64` (a 64-row loop) and
  `whisper_decode_loop_c63` (the full loop continuing from 63 prefilled positions); the engine runs
  the short loop and continues when it fills up (text-identical on the 49 clips; −0.08 ms/step on
  Small). It puts three while loops in one asset, which broke the load-safety rule below.

**Load-safety rule: one loop function per asset.** MPSGraph segfaults in
`GPU::WhileOpHandler::WhileOpHandler` (null + 8) while initializing a specialized module that
contains loops. Whether it does depends on the graph AND on the host binary: the 3-loop Medium asset
crashed 100 % of loads (even loading only `whisper_encode_kv`) in one build of the benchmark tool and
0 % in another build with identical code on that path; with one loop it loaded in both. See the
2026-12-09 "fourth pass" findings in COREAI-SPEED-PLAYBOOK.md.

Measured (M5 Pro, GPU, warm median of 10 after 2, alternating with MLX in the same batch; parity on
the 49-clip set: 23 English incl. `fixtures/sample.wav` + 26 FLEURS clips in 13 languages, text-identical
to `whisper_convert.reference`; the published column is the 0.x palette4 asset on the same clips):

| model | v3 loop int8 (before) | v4 int8 | mlx-whisper 4-bit | mlx 8-bit | v4 parity | published | MLX 4-bit / 8-bit parity |
|---|---|---|---|---|---|---|---|
| small | 64.3 / 101.3 | **59.0 / 91.4** | 71.1 / 102.9 | 72.2 / 110.0 | 44/49 | 24/49 | 18/49 / 37/49 |
| medium | 166.8 / 275.4 | **142.1 / 232.3** | 170.5 / 257.3 | 195.6 / 301.0 | 49/49 | 27/49 | 29/49 / 35/49 |
| large-v3 | 293.0 / 486.3 | **258.7 / 409.6** | 302.7 / 427.0 | 344.5 / 520.0 | 47/49 | 31/49 | 37/49 / 35/49 |

Step costs (microbenchmark, forced steps, int8 decoder): Small 1.79 ms/step (v3) -> 1.66 (metal
self-attention) -> 1.58 (also a 64-row cache); Medium with metal self-attention: cross-attention by
SDPA ~1.5 ms of a ~4.3 ms step (no cross-attention: 2.8 ms). int4-b32 on fc1/fc2 (`--dec-int4 fc1,fc2`):
Large v3 252 / 398 ms but parity 42/49, Medium 40/49 — the int8 builds already beat MLX, so not used.
Sizes 414 / 1198 / 2357 MB (published palette4: 634 / 1897 / 3773); peak footprint 0.49 / 0.88 / 1.42 GB.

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

`--quantize {none,palette4,palette6}` palettizes the encoder; that is how the 0.x assets were
built. The shipped `<id>-v2.aimodel` assets use `--graph v2|v3|v4` with `--dec-quantize int8-b32`
(see the v2, v3 and v4 sections above and each model's `notes` in `models.json`).

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from the upstream Whisper checkpoint
  (`openai/whisper-*`, MIT); retain its license + attribution when redistributing.
