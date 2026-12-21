# convert/cohere-transcribe-2 — Cohere Transcribe 2 (Nano / 2.0) → Core AI `.aimodel`

Converts **Cohere Transcribe 2** — [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M) and [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(2B), released 2026-12-07 — into Core AI `.aimodel` assets for the `cohere2`
backend (`Sources/VoixfulEngine/Cohere2/`). Both checkpoints are Apache-2.0 and
not gated. This is a different architecture from `convert/cohere-transcribe`
(the 03-2026 model); nothing is shared with it.

> **Status: both sizes converted and validated on-device** (M5 Pro, macOS 27
> build 26B123, coreai-torch 0.4.4, coreai-opt 0.5.0, transformers 5.27.0).
> Shipping builds (v2: fast int8 encoder, fp16 fast decoder, timestamp heads — see
> "Fast encoder (v2)" below; the first palette8 builds were replaced):
> `cohere-transcribe-2.0-nano-v2.aimodel` (610 MB) and
> `cohere-transcribe-2.0-v2.aimodel` (2.4 GB), published on Hugging Face
> as `AustinJiangH/voixful-cohere-transcribe-2.0-nano` and
> `AustinJiangH/voixful-cohere-transcribe-2.0` (repo root = the `.aimodel`
> contents; both `models.json` entries are downloadable).
>
> **v2 build contents:** `cohere-transcribe-2.0-nano-v2.aimodel` (610 MB)
> and `cohere-transcribe-2.0-v2.aimodel` (2443 MB) — the [fast encoder](#fast-encoder-v2)
> (composite ops, fused weights, int8 per-32-block weights) in six windows, the
> fused decoder companion with prompt prefill, and split word-timestamp heads,
> all in one asset directory. Faster than mlx-audio on both sizes; see
> [Fast encoder (v2)](#fast-encoder-v2).

## Architecture (`model_type: cohere_asr_v2`, transformers ≥ 5.27)

| | Nano | 2.0 |
|---|---|---|
| encoder | FastConformer, 24 × 768, 8 heads, FF 2304 | 48 × 1280, 8 heads, FF 3840 |
| encoder details | conv subsampling ×8 (k3/s2, depthwise-separable), RoPE, per-head QK RMSNorm, SwiGLU macaron FFs, RMSNorm (eps 2.4e-10), conv module k9 + BatchNorm | same |
| projector | linear 768 → 1024 | 1280 → 1024 |
| decoder | 4 layers, hidden 1024, 8 heads / 4 KV heads (GQA), head_dim 128, RoPE, QK norm, SwiGLU 3072, cross-attention (QK norm, no RoPE) | 8 layers, same widths |
| vocab | 16384, tied embedding / output head, byte-fallback BPE (`tokenizer.json`) | same |
| front end | 128-bin slaney log-mel, preemphasis 0.97, n_fft 512 / win 400 / hop 160, **zero**-padded centred STFT, per-feature normalization | same |

Not exported: `fp8_scales.safetensors`. The alignment heads (word timestamps) are
exported only with `--alignment-heads` (see [Word timestamps](#word-timestamps)).

## `.aimodel` entrypoints (the detection + engine contract)

```
encode_<F>(mel [1,128,F] f32, length [1] i32)            # v2: F = 500/800/1200/1800/2600/3500 (5-35 s);
                                                         # 0.5.0 assets: 800/1600/3500
    -> cross_k, cross_v [L, 8, 438, 128] f16             # every decoder layer's cross-attn K/V (k_norm applied),
                                                         # zero-padded to the 35 s window's 438 frames
    [-> h_ts, h_wb [1, T, hidden] f16]                   # v2 with timestamp heads: outputs of encoder blocks
                                                         # word_timestamp_layer / word_boundary_layer (T = enc frames)
step_cohere2(tok [1] i32, pos [1] i32, enc_len [1] i32, cross_k, cross_v)
    + states k_cache / v_cache [L, 4, 512, 128] f16      # one-hot blend writes
    -> token [1] i32                                     # greedy argmax in-graph
```

Optional companion, `decoder.aimodel/` inside the asset directory (written by
`python -m cohere2_convert.decoder`, see [Fast decoder](#fast-decoder-decoderaimodel)):

```
decode_k8(toks [8] i32, nforced [1] i32, pos [1] i32, enc_len [1] i32,
          cross_k, cross_v [L, 8, 438, 128] f16,
          k_cache, v_cache [L, 4, 512, 128] f16)          # plain inputs, read-only
    -> tokens [8] i32,                                   # argmax after each of the 8 steps
       new_k, new_v [L, 4, 8, 128] f16                   # this dispatch's cache rows (host copies them in at pos)
prefill_p6k8(toks [6] i32, enc_len [1] i32, cross_k, cross_v)   # v2: the prompt in one parallel pass + 8 steps
    -> tokens [9] i32, new_k, new_v [L, 4, 14, 128] f16  # predictions for positions 6..14; cache rows 0..13
```

Optional timestamp companion, `timestamps.aimodel/` (v2, `--alignment-heads` with
the default `--timestamp-layout split`; see [Word timestamps](#word-timestamps)):

```
heads_<F>(h_ts, h_wb [1, T, hidden] f16, mel [1,128,F] f32, length [1] i32)
    -> ctc_logprobs [1, T, 14965] f16, boundary [1, F, 2] f32
```

`step_cohere2` is the detection key (`ModelBackend.classify` checks it before the
03-2026 Cohere `decode_*` rule). Bundled inside the asset dir: `cohere2.json`
(geometry, window table, prompt / mode / language token ids), `tokens.json`
(id → bytes, for host detokenize) and `mel_filters.f32` (the processor's exact
`[128, 257]` slaney filterbank).

Host glue (Swift engine, mirrored in `pipeline.py`): log-mel on the host
(`Cohere2Mel`), smallest window that fits, `encode_<F>`, then `step_cohere2` over
the 6-token prompt `▁ <|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|>`
(positions 0–5) and greedily until `<|endoftext|>` (512 positions max, like
upstream's `max_length`).

`length` drives in-graph masks that make a padded window exactly equal to HF's
unpadded forward: the subsampler zeroes padded steps after every conv, encoder
attention masks padded keys, the conv module zeroes padded frames before the
depthwise conv, and the decoder masks cross-attention keys ≥ `enc_len`.

### Core AI choices

- **fp16-safe RMSNorm.** The encoder's last blocks carry values up to ~900;
  squaring them in RMSNorm overflows fp16 (GPU / ANE). Each norm pre-scales its
  input by a power of two calibrated on the fixture + one upstream clip per
  language (`calibrate_norm_scales`: max |x|/s ≤ 16). Exact in fp32.
- **KV cache** as Core AI states with one-hot blend writes (the shallow decoder
  graph is where that pattern is safe); **cross K/V as plain inputs** (torch.export
  bakes read-only buffers as constants, so they cannot be states).
- **GQA** with a 4-D `repeat_interleave`; no 5-D reshapes, no data-dependent
  gathers beyond the token embedding and the RoPE row (`F.embedding(pos)`).
- **Mel on the host**, not in-graph: power spectra overflow fp16 and the
  per-feature statistics depend on the whole clip.

## Setup

Own venv (do **not** share with `convert/cohere-transcribe`, which pins
`transformers<5`):

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate              # must be ACTIVE: coreai_opt JIT-builds a C++ ext (ninja)
uv pip install -e .
uv pip install --pre "coreai-opt>=0.2.1"
```

## Convert

```sh
# v2 (everything in one asset directory; ~15 min Nano, ~35 min 2.0 on an M5 Pro)
python -m cohere2_convert.convert --model nano --alignment-heads palette8 --decoder-companion --skip-check \
    --output ~/.cache/voixful/models/cohere-transcribe-2.0-nano-v2.aimodel
python -m cohere2_convert.convert --model 2.0 --alignment-heads palette8 --decoder-companion --skip-check \
    --output ~/.cache/voixful/models/cohere-transcribe-2.0-v2.aimodel
# the published 0.5.0 builds
python -m cohere2_convert.convert --model nano --encoder-graph legacy --quantize palette8 \
    --output ~/.cache/voixful/models/cohere-transcribe-2.0-nano-palette8.aimodel
```

Options: `--windows 500,800,1200,1800,2600,3500` (default), `--encoder-graph fast|legacy`
(default fast), `--quantize int8-b32|int8|none|palette4|palette6|palette8` (encoder +
projector; default int8-b32, int8 only with the fast graph), `--decoder-companion`
(also write `decoder.aimodel/`), `--alignment-heads off|none|palette*`,
`--timestamp-layout split|fused` (fused = the earlier `encode_ts_<F>` functions),
`--skip-check` (skip the torch self-check, ~1.5 s per token with palettized modules;
check on device with `parity.py` instead), `--conv-quantize auto|same|none|palette*`, `--decoder-quantize same|none|palette4|palette6|palette8`
(decoder incl. its cross-attention K/V projections), `--check-wav` (default: the
calibration clips), `--no-export`. The converter refuses to overwrite an existing
output (a stale `coreai-cache` specialization would decode garbage).

## Fast encoder (v2)

`fast_encoder.py` rebuilds `encode_<F>` the way the fast decoder was built: the
Core AI GPU path encodes every op on the CPU, so op count matters as much as FLOPs.

- every RMSNorm is the composite `rms_norm` (fp32 accumulation inside), the
  per-head q and k norms of a block are one composite over `[1, 2H, T, D]`;
- self-attention is `F.scaled_dot_product_attention` → composite
  `scaled_dot_product_attention`;
- q/k/v, each SwiGLU's gate/up and every decoder layer's cross-attention K and V
  are single Linears; the macaron 0.5 is folded into `down_proj`, BatchNorm into
  the depthwise conv; the conv module's pointwise convs are Linears (no layout
  transposes);
- fp16 activations; weights int8 with one scale per 32 input channels
  (`--quantize int8-b32`; the k9 depthwise convs and the subsampler stay fp16);
- the block outputs the alignment heads read are explicit outputs (`taps`) —
  no more swapping `models.rms_norm` during export.

Same math as `Cohere2EncoderForCoreAI` (fp32 torch: cross K/V within fp16
rounding). Measurements: M5 Pro, GPU (`.neuralEngine` placement runs the same
Metal path: identical timings within noise), warm, `c2bench`-style interleaved
runs on an idle machine, best / median ms over 15 passes. Clips: FLEURS
`en_us-1671__row_000110` (10.0 s) and `en_us-1852__row_000300` (25.7 s),
`en`, clean mode. mlx-audio 0.6.10, bf16, dither 0, same clips, one
encode + greedy loop per pass (`generate`'s body); "per token" = decode time /
generated tokens (Voixful's includes the prompt and up to 7 tokens past EOS).

| | encode | per token | total |
|---|---|---|---|
| Nano 10 s: MLX | 21.1 / 21.8 | 1.08 / 1.08 | 59.0 / 60.0 |
| Nano 10 s: 0.5.1 `-dec16` | 39.2 / 39.6 | 1.49 / 1.53 | 93.1 / 94.2 |
| **Nano 10 s: v2** | **11.7 / 12.3** | **1.18 / 1.20** | **54.1 / 55.9** |
| Nano 25.7 s: MLX | 32.5 / 33.0 | 1.09 / 1.09 | 103.2 / 104.0 |
| Nano 25.7 s: 0.5.1 `-dec16` | 73.6 / 74.0 | 1.22 / 1.24 | 156.8 / 157.9 |
| **Nano 25.7 s: v2** | **16.9 / 17.2** | **1.14 / 1.15** | **94.0 / 95.5** |
| 2.0 10 s: MLX | 63.7 / 65.2 | 1.77 / 1.79 | 126.0 / 128.1 |
| 2.0 10 s: 0.5.1 `-dec16` | 180.8 / 182.2 | 2.68 / 2.72 | 276.5 / 278.5 |
| **2.0 10 s: v2** | **46.1 / 46.6** | **2.10 / 2.17** | **120.8 / 123.5** |
| 2.0 25.7 s: MLX | 117.6 / 118.6 | 1.77 / 1.80 | 229.2 / 233.0 |
| 2.0 25.7 s: 0.5.1 `-dec16` | 328.5 / 331.3 | 2.24 / 2.29 | 474.0 / 478.1 |
| **2.0 25.7 s: v2** | **74.2 / 75.1** | **1.87 / 1.91** | **195.7 / 197.5** |

What each step bought (encode ms, same clips; earlier steps measured with the
old 800/1600/3500 windows, so the 10 s clip ran in the 16 s window and the 25.7 s
one in the 35 s window):

| encoder | Nano 10 s / 25.7 s | 2.0 10 s / 25.7 s |
|---|---|---|
| 0.5.0 graph, palette8 | 39 / 74 | 181 / 329 |
| fast graph, fp16 | 11.1 / 20.0 | 43.4 / 81.5 |
| fast graph, int8-b32 (same windows) | 12.6 / 21.9 | — |
| + windows 12 s / 26 s (v2) | 11.7 / 16.9 | 46.1 / 74.2 |

The Nano encoder is overhead-bound below ~16 s (≈9 ms at 3 s, 12 ms at 16 s,
21 ms at 35 s); the 2.0 encoder costs ≈24 ms + 1.8 ms per second of window.

**Precision**, by measurement (fast graph; token-exact vs upstream on the 29 clips,
encode ms at the 16 s / 35 s windows):

| weights | Nano exact | 2.0 exact | Nano encode | 2.0 encode (12 / 26 / 35 s) | memory |
|---|---|---|---|---|---|
| fp16 | 29/29 | 28/29¹ | 12.1 / 20.6 | 46 (16 s) / — / 86 | **duplicated per function** at specialization: 2.0 with 3 windows = 11 GB of specialized weights, 24 GB RSS |
| int8 per channel | 27/29 | — | ≈ fp16 | — | shared (Nano RSS 1.3 GB) |
| **int8, 32-channel blocks** | **28/29** | **29/29** | 12.6 / 21.9 | 44.8 / 72.8 / 88.1 | shared |
| palette8 (k-means LUT) | 26/29 | — | 16.2 / 25.1 | 53.5 / 84.9 / 101.3 | shared |

¹ fp16 encoder + fused decoder, before the int8 choice. Palettizing the fast graph
takes 14 s (Nano) / 47 s (2.0); int8 18 s / ~1 min. The one Nano diff is a
Chinese "。" read as "，" (WER 0); the earlier companion diffs (pl on Nano; the
dropped Japanese comma and "p.n.e." on 2.0) are gone.

**Windows.** Each encoder function adds ~1.4 s (Nano) / ~3-4 s (2.0) to the
one-time specialization, ~0.3 / 0.8 s to its (background, prewarmed) load and
a little resident memory; weights are shared. Dictation is mostly 2–25 s, so six
windows — 5 / 8 / 12 / 18 / 26 / 35 s — pad 2–25 s audio by ~3 s on average
(the old three windows: ~8 s, i.e. ~14 ms more 2.0 encoder per pass). Twelve
windows were tried: 25 functions made each load 1.3 s, the cold specialization
37 s and the Nano footprint 2.3 GB, for ~1 s less padding. An `encode_ts_<F>`
per window doubled the function count the same way (Nano: footprint 0.9 →
1.5 GB, cold specialization 10 → 20 s even when timestamps are never used), hence
the split timestamp layout (see [Word timestamps](#word-timestamps)). A
dynamic-length encoder exports (mel frames = 8·t) but compiles each new length
on first use (0.4–1 s), so it is no substitute.

**Cost of the v2 assets** (measured):

| | size | peak footprint (plain) | RSS | first-ever specialization | load per encode function (warm cache) |
|---|---|---|---|---|---|
| Nano 0.5.1 `-dec16` | 573 MB | 0.86 GB | 1.1 GB | 5.9–6.5 s | 0.22 s |
| **Nano v2** | **610 MB** (main 451 + decoder 146 + timestamps 13) | **0.82 GB** | 1.7 GB | 7.8–10.8 s | 0.29–0.31 s |
| 2.0 0.5.1 `-dec16` | 2.2 GB | 1.05 GB | 4.7 GB | 14.3–16.3 s | 0.62 s |
| **2.0 v2** | **2443 MB** (main 2163 + 259 + 21) | **2.75 GB** | 7.5 GB | 30 s | 0.83 s |

The 2.0 footprint grew because the fast graph's quantized weights live in GPU-owned
memory (`footprint`: 1.8 GB "owned physical footprint (graphics)" vs 0.24 GB for
the 0.5.0 graph, whose palettized weights stayed file-mapped); a palette8 build of
the fast graph measured 2.47 GB, so int8 is not the cause. The first timestamp
request loads one `heads_<F>` (peak footprint +0.7 GB on 2.0 / +0.5 GB on Nano
while it compiles). CPU placement (reference only): Nano v2 10 s / 25.7 s total
742 / 1280 ms.

Profile of what remains vs MLX: the encoder is 1.4–1.9× faster than MLX on both
sizes. Decoder steps cost the same as MLX's tokens (Nano ~1.05 ms per step, CPU
op encoding bound — a `sample` of the decode loop shows 94 % of the engine thread inside
`MPSGraphExecutable encode…` / `GPURegionRuntime::encodeOp` and 6 % in
`waitUntilCompleted`); Voixful's per-token
figure is higher only because a `decode_k8` dispatch runs up to 7 steps past
EOS. Mel on the host is 1.6 / 3.2 ms (10 / 25.7 s).

## Fast decoder (`decoder.aimodel`)

```sh
python -m cohere2_convert.decoder --model nano \
    --output ~/.cache/voixful/models/cohere-transcribe-2.0-nano-palette8-dec16.aimodel/decoder.aimodel
python -m cohere2_convert.decoder --model 2.0 \
    --output ~/.cache/voixful/models/cohere-transcribe-2.0-palette8-dec16.aimodel/decoder.aimodel
```

(`--unroll 4,8` for several K, `--dtype float32`.) The `-dec16` assets are the
0.5.0 `palette8` assets plus this subdirectory. Their encoder functions are
byte-identical, so nothing is re-palettized. Sizes: Nano decoder 145 MB (asset
573 MB), 2.0 decoder 257 MB (asset 2.2 GB). `Cohere2Engine` uses the companion
when `decoder.aimodel/decoder.json` exists and falls back to `step_cohere2`
otherwise; `VOIXFUL_COHERE2_COMPANION=0` forces the fallback.

Why it exists: `step_cohere2` costs 5 ms per token on an idle GPU and 18–28 ms
while another process (video rendering, MLX) uses the GPU. There are two
reasons for this.

- **Nothing runs on the ANE.** With `preferredComputeUnitKind: .neuralEngine`
  both encoder and decoder execute as Metal work through the MPSGraph delegate.
  The Instruments `Core AI` template records zero ANE intervals and the same
  GPU command buffers as `.gpu`. So "ANE" and "GPU" are the same placement
  here, and the 5.2 ms/step in the table below was an uncontended GPU.
  (That changed on macOS 27.3 / 26C62: `.neuralEngine` now really dispatches
  ANE regions and aborts in `ANERegion.mm` with MPSGraph error -19, so after
  0.7.1 both instances default to `.gpu`.)
- **Per-op CPU encoding dominates, and every dispatch waits in the GPU queue.**
  A step is ~760 primitive ops. The Time Profiler shows the CPU encoding them
  one by one (`GPURegionRuntime::encodeOp`, buffer allocation). The GPU work
  per token is only ~1.5–2 ms. Under contention each of the step's ~2.6
  command buffers per token also queues behind the other process's work. In
  one trace, 4.4 ms of GPU time per token took 34 ms of wall time.

What the companion does, all measured on Nano on GPU, uncontended, ms per token:

| decoder graph | ms/token |
|---|---|
| `step_cohere2` (palette8, states) | 5.2–7 |
| same step, fp16 weights (`decode_k1` primitive ops) | 6–7.5 |
| 8 steps per dispatch, functional K/V (`decode_k8`, primitive ops, fp32) | 3.0–4.4 |
| + Core AI composite `rms_norm` / `scaled_dot_product_attention` (fp32) | 2.4–3.0 |
| + fp16 weights and activations (**shipped**) | **2.2–2.3** |
| K = 4 / 16 instead of 8 | 2.5–3.3 / 2.9–3.5 (no better; K = 8 also bounds the overrun past EOS to ≤ 7 tokens) |
| hand-grouped GQA matmuls + `F.rms_norm` (no composites) | 5.3 (rejected: more kernels) |
| chained async `encode` of `step_cohere2` (no host sync per step) | 3.3–3.7 (not adopted: needs on-device state writes) |
| v2: + fused q/k/v, gate/up and q/k-norm weights (`--graph fused`) | 1.48 vs 1.56 interleaved (10 s clip) |
| v2: + `prefill_p6k8` (prompt in one parallel pass; 10 s clip: 5 dispatches instead of 6) | 1.18–1.20 (2.0: 2.10, was 2.68) |

For reference, mlx-audio 0.6.10 runs the same model in bf16 at 1.7 ms/token
(8-bit: 1.2–1.4). The remaining gap is Core AI's per-op CPU encoding: ~400
real kernels per step against MLX's fused attention / norm kernels.

Parity on the 29 clips (vs upstream fp32, explicit language, clean mode):
Nano **28/29** token-exact (0.5.0 palette8 decoder: 25/29), mean WER vs
upstream 0.17 % (0.23 %). 2.0 **27/29** (0.5.0 palette8: 29/29), 0.17 % (0). The two
2.0 diffs are a dropped Japanese comma and "p.n.e." → "p.n. erą". An fp32
build of the companion gives the same 27/29, so fp16 is not the cause.

## Parity

```sh
python -m cohere2_convert.parity --model nano --torch                  # export wrappers vs HF
python -m cohere2_convert.parity --model nano --asset <x>.aimodel \
    --voixful ../../.build/release/voixful [--compute ane:ane] [--mode clean]
```

Clips: the upstream repos' `tests/audio` (two FLEURS clips per language, 14
languages) plus `fixtures/sample.wav`, each decoded with its language passed
explicitly. The reference is upstream `generate` (greedy) with **dither 0** —
NeMo's front end, which the Swift engine ports; transformers' default adds a
seeded 1e-5 dither (`--dither` reproduces it). Token agreement uses the ids the
engine prints under `COHERE2_TRACE=1`.

## Measurements of the first builds (0.5.0, palette8; M5 Pro, "ANE" placement)

> This section measures the 0.5.0 palette builds; "shipped" here means shipped in 0.5.0.
> The current `<id>-v2.aimodel` builds are measured in [Fast encoder (v2)](#fast-encoder-v2).

Parity columns: 29 clips (2 FLEURS clips × 14 languages + `fixtures/sample.wav`),
language explicit, `clean` mode, vs upstream transformers fp32 (dither 0). "WER
vs human" is the mean over the 29 clips (CER for zh/ja/ko) against the FLEURS
references; upstream itself scores 10.35 (Nano) / 9.02 (2.0) on the same clips.
Timing: warm CLI pass on the 5.5 s fixture (`COHERE2_TRACE=1`: encode + decode;
mel is ~1 ms), peak RSS from `/usr/bin/time -l`, function load per process.

**Nano** (unquantized export was 29/29 token-exact incl. the Swift mel — the
whole port is exact; every diff below is palettization):

| build (encoder / decoder) | size | token-exact | WER vs upstream | WER vs human | warm pass | per step | peak RSS | load |
|---|---|---|---|---|---|---|---|---|
| none (fp32) | 1694 MB | 29/29 | 0 | 10.35 | 150 ms | 3.0 ms | 9.6 GB | 1.15 s |
| palette4 / palette4 | 225 MB | 16/29 | 1.97 % | 10.80 | — | — | — | — |
| palette4 / palette6 | 240 MB | 16/29 | 1.26 % | 11.09 | 151 ms | 3.0 ms | 1.35 GB | 0.26 s |
| palette6 / palette6 (all Conv1d 6-bit) | — | fails to specialize (`mps.permute` type inference on the palettized pointwise Conv1d) | | | | | | |
| palette6 (Conv1d 8-bit) / palette6 | 339 MB | 24/29 | 0.35 % | 10.22 | — | — | — | — |
| palette6 (Conv1d 8-bit) / palette8 | 358 MB | 26/29 | 0.29 % | 10.22 | 220 ms | 5.1 ms | **7.9 GB** | 0.94 s |
| palette8 / palette4 | 389 MB | 19/29 | 0.96 % | 9.97 | 214 ms | 5.0 ms | 0.85 GB | 0.24 s |
| palette8 / palette6 | 410 MB | 24/29 | 0.31 % | 10.12 | 152 ms | 3.0 ms | 1.71 GB | 0.29 s |
| **palette8 / palette8 (shipped)** | **429 MB** | **25/29** | **0.23 %** | **10.12** | **221 ms** | **5.2 ms** | **0.94 GB** | **0.25 s** |

**2.0 (2B):**

| build | size | token-exact | WER vs upstream | WER vs human | warm pass | per step | peak RSS | load |
|---|---|---|---|---|---|---|---|---|
| **palette8 / palette8 (shipped)** | **2050 MB** | **29/29** | **0** | **9.02** | **405 ms** | **8.2 ms** | **4.3 GB** | **0.64 s** |
| palette4 / palette6 | 1073 MB | 19/29 | 0.80 % | 9.16 | 304 ms | 5.3 ms | 3.7 GB | 0.68 s |

Findings:
- **4-bit encoders drift** on about half the clips (a word or a punctuation
  mark each) for both sizes; the decoder's bit depth matters much less.
- **6-bit encoder weights don't stay compressed at runtime** on this OS: 7.9 GB
  RSS and ~1 s load for a 358 MB asset (palette4 / palette8 stay at ~1 GB).
  With 6-bit pointwise Conv1d the asset does not even specialize, hence the
  converter's `--conv-quantize auto` (Conv1d at 8-bit under a palette6 encoder).
- Per-step decode cost depends on the decoder palette in a non-monotonic way
  (palette6 3.0 ms, palette4/palette8 5.0–5.2 ms on Nano), all well below the
  encoder cost for typical clips.
- Shipped palette8/palette8 for both: best fidelity per byte that keeps memory
  low (Nano 0.94 GB peak). Nano palette8/palette6 is the faster alternative
  (152 ms, 1.7 GB peak); 2.0 palette4/palette6 halves the download (1.07 GB) for
  +0.14 pt WER on these clips.

**Placement** (shipped builds, 5.5 s fixture): ANE/ANE (default) = GPU/GPU
timings and RSS (the runtime appears to place both the same); CPU encoder is
2.8× (Nano 161 ms) / 5.6× (2.0 855 ms) slower with 2–2.5× the RSS. Transcripts
are identical across CPU / GPU / ANE on a 13-clip subset, so the fp16 encoder is
safe (thanks to the norm pre-scales) and every remaining diff is palettization.

**Latency / RTF / cold start** (shipped builds, warm passes excluding the
one-time function load; `voixful transcribe`):

| | 5.5 s fixture | 25.7 s clip | 68.4 s clip (3 long-form passes) | cold first run (empty specialization cache) |
|---|---|---|---|---|
| Nano | 227 ms (RTF 0.041) | 477 ms (0.019) | 1.28 s (0.019) | 6.0 s wall, 1.2 GB peak |
| 2.0 | 420 ms (0.076) | 943 ms (0.037) | 2.61 s (0.038) | 14.6 s wall, 4.9 GB peak |

Warm whole-process wall for the fixture: Nano 0.51 s, 2.0 1.13 s (function loads
0.25 / 0.64 s, hidden by `prepare()` prewarm in session use).

**End to end** (CLI): 68 s English and 61 s German clips transcribe in three
long-form chunks; 0.3 s / 0.6 s clips give "The quick." / "The quick brown";
pure digital silence, 5 s of faint noise and a sub-frame clip give an empty
transcript.

**No-signal guard.** The per-feature normalization rescales every mel bin to
unit variance, so it is scale-free: on digital silence with a lone transient
the 1–4 frames that carry it become ±20σ outliers against a perfectly flat
floor (on exact zeros, the only "signal" is rounding residue). Those features
are out of distribution and the output is arbitrary — upstream's float32
statistics leave a residue (a constant −0.276 on exact zeros) that it answers
with nothing, while this port's double-precision statistics made Nano
hallucinate a sentence on: exact zeros, one 1-LSB sample (mid-clip or at 0),
two 1-LSB clicks, a 1-LSB DC offset, a −60 dBFS (1e-3) single-sample click, and
a sub-LSB (1e-5) steady 440 Hz tone. Feeding the port's features into upstream's
fp32 model reproduces the hallucinations and the processor's features don't, so
the cause is the front end, not palettization. Upstream (dither 0) returns
nothing on every one of them. Energy is the wrong quantity to guard on — the
1-LSB click carries more than the fixture scaled to an 8e-6 peak, which still
transcribes, and Nano's output was non-monotonic in click level (1e-4 and 1e-2
were empty, 3e-5 and 1e-3 hallucinated). The engine instead counts *active
frames* — frames whose normalized features exceed 1σ in some bin — and returns
nothing below 6 (60 ms). Measured on 5 s clips: all inputs above have 0–4;
0.1 s of the fixture in digital zeros at an 8e-6 peak has 8, real recordings
hundreds. Remaining difference: 0.3 s of the fixture at an 8e-6 peak gives
"I'm sorry." with `en` where upstream gives nothing (21 active frames — real,
if faint, speech; not a guard case).

## Language selection, auto-detection and code-switching

`--language <locale>` / a `Locale` picks the prompt's language token;
`--language auto` (`und`, `mul`; `Locale.autoDetect` in Swift) sends
`<|unklang|>` and the model detects the language — separately in every pass
(each ~30 s long-form chunk, each live refresh). **Limit: a language switch
inside one pass can lose a whole sentence** (upstream does the same; below); it
works best when each language runs for a while. A locale outside the 14 (e.g.
`ru-RU`) falls back to auto-detect rather than failing
(`Cohere2Engine.isSupported(_:)`, plus one log line per engine and locale);
`yue` and `cmn` map to `zh` (one Chinese token, trained on Mandarin). Nothing on the Voixful side pins one language: the prompt
is just the one token, every long-form chunk and every live refresh is a separate
pass that detects on its own, the detokenizer does no language-specific
normalization, and chunks are rejoined with a space except between two
Chinese/Japanese characters. The model never reports the language it chose, so
`detectedLanguage` stays nil.

`codeswitch.py` measures auto vs explicit (mixed error rate: WER with Han/kana
characters as single tokens), on device, against upstream transformers on the
same audio (both sizes: on-device results equal upstream's except for a few
single words):

| set | clips | Nano auto | Nano explicit | 2.0 auto | 2.0 explicit |
|---|---|---|---|---|---|
| short monolingual `say` phrases, 1.0–3.5 s, 9 languages | 18 | 0.50 | **0.09** | 0.22 | **0.04** |
| intra-sentence switches (`say`, same voice, 3.4–4.8 s, 10 pairs) | 10 | 0.41 | **0.25** | 0.35 | **0.19** |
| two FLEURS clips of different languages, ~20 s | 7 | 0.28 | **0.26** | 0.21 | **0.18** |
| FLEURS single-language clips (10–26 s, parity set) | 29 | ≈ explicit (26/29 token-identical to upstream auto) | | ≈ explicit (28/29) | |

What we see:
- **Short audio:** auto mis-detects 1 s phrases (German "Bis morgen früh." →
  "This Morgan 3."; Korean/Chinese → Japanese kana) on both sizes, and Nano also
  a 3 s Korean phrase. Explicit gets them right. Live mode shows the same:
  growing prefixes of the mixed clips are in the same language under auto and
  explicit from 2 s on (a few single-word differences), but 1 s prefixes can come out in the wrong language (Arabic → Japanese on
  Nano, French/Arabic → English on 2.0); later refreshes correct it.
- **Intra-sentence switching works when the language model "expects" it:**
  en↔de, de↔en, zh↔en, ja↔en, en↔es transcribe both languages verbatim in auto
  (and even with the first language explicit). Romance/Korean-first phrases
  synthesized by `say` (es, pt, fr, it, ko + English insert) are mostly garbled
  in auto on both sizes; with the first language explicit they improve but the
  English insert is often lost. These are 3–5 s TTS clips, i.e. inside the
  model's documented weak spot (auto under ~4 s).
- **Language change between sentences in one ~20 s pass:** the model sometimes
  transcribes only one of the two sentences — in auto *and* explicit, on both
  sizes and in upstream transformers (e.g. en→de: only the German sentence;
  ja→en: only the Japanese), and 2.0 in auto rewrote a French sentence partly in
  Spanish before a Spanish one. Long audio is better when each pass holds one
  language: chunks are decoded independently, so a 75 s en→de→fr recording came
  out fully correct in auto on both sizes, through the CLI and through the live
  transcriber (head commits every ~24 s; partials switch language as the
  utterance grows). It is not when languages change faster than the passes: an
  81 s en→de→ja→fr→zh recording (10/10/10/24/25 s, FLEURS) in auto lost the
  English and Japanese sentences on both sizes in batch — the first ~31 s chunk
  holds en+de+ja and the model kept only the German; upstream transformers on
  the same 31 s gives the identical German-only output on both sizes, while each
  language alone transcribes correctly. French and Chinese, one per chunk, were
  right. Live (5× real time) lost the English (its pass also held German) and
  the first half of the French: the ~24 s head commit happened to fall inside
  the French sentence, so its first half shared a committed pass with the
  Japanese and was dropped. The drops follow which languages share a pass, not
  the chunk/commit boundaries themselves.
- **Default:** explicit (the locale; the CLI default stays `en-US`). It is never
  worse when the language is known and much better on short audio — the live
  path's early partials and short dictations. Use auto for unknown or changing
  languages, ideally on recordings longer than a few seconds per language.

## Word timestamps

**v2 (split layout, the default with the fast encoder).** `--alignment-heads palette8`
makes every `encode_<F>` also return the outputs of encoder blocks
`word_timestamp_layer` / `word_boundary_layer` (`h_ts`, `h_wb`, fp16) and writes
the heads alone as `heads_<F>` into `timestamps.aimodel/` (13 MB Nano, 21 MB
2.0); `cohere2_alignment.json` says `"mode": "split"`. Plain passes return the
two tensors and ignore them (no measurable cost); a timestamp pass adds one small
dispatch: +5-6 ms on 5.5 s, +15 ms on 25.7 s (both sizes; warm, idle M5 Pro,
best of 10). The heads load on first timestamp use, not in prewarm. The taps
are explicit outputs of the fast encoder graph, so the export no longer swaps
`models.rms_norm`. Accuracy (same test, v2 assets):

| | Nano v2 | 2.0 v2 |
|---|---|---|
| all (2338 / 2296 boundaries) | 0 / 5 / 370 (99 %) | 0 / 5 / 480 (99 %) |
| en | 0 / 10 / 100 (99 %) | 0 / 10 / 100 (99 %) |
| zh | 0 / 5 / 320 (98 %) | 0 / 5 / 480 (96 %) |
| ja | 0 / 160 / 240 (92 %) | 0 / 80 / 240 (94 %) |
| other 11 languages | 0 / 0-10 / <= 10, one 370 (pl) | 0 / 0-10 / <= 80 |

Nano improved (the 990 ms vi outlier is gone, ja 84 → 92 %); 2.0 is unchanged
except Japanese (99 → 94 % within 40 ms, the fp16 near-tie effect below).

**0.5.1 layout (`--timestamp-layout fused`, and the earlier `-ts` builds).**
Per window, `encode_ts_<F>`: `encode_<F>` plus upstream's two alignment heads,
sharing the encoder weights, with two more outputs:

```
encode_ts_<F>(mel, length) -> cross_k, cross_v          # identical to encode_<F>
                           -> ctc_logprobs [1, T, 14965] f16   # word timestamp (CTC) head, log-softmax, 80 ms frames
                           -> boundary [1, F, 2] f32           # word boundary head: start/end logits, 10 ms frames
```

plus `alignment_tokenizer.json` (upstream's `alignment_tokenizer/tokenizer.json`,
verbatim) and `cohere2_alignment.json` (blank id, DP constants). The Swift engine
(`Cohere2Alignment.swift`) ports `CohereAsrV2Processor.align_word_timestamps`:
words (whitespace split; ja/zh per decoder token), alignment-BPE labels, CTC
Viterbi (torchaudio `forced_align` recursion and tie-breaks), word spans x 8,
then the boundary-head DP (+-48 frames, 0.05/frame penalty, >= 6 frames per
word). Upstream details are in the docstring of `alignment.py`.

**Opt-in.** Plain transcription still runs `encode_<F>`; only
`transcribe(..., wordTimestamps: true)` (the transcriber's
`.audioTimeRange` attribute option, the CLI's `--timestamps` / `--format srt|vtt`)
runs `encode_ts_<F>`. Assets without the heads (the published ones) keep working,
text only. Warm passes (M5 Pro, ANE/ANE, shared busy machine, 15 interleaved
rounds, best / median ms):

| | published asset | `-ts`, no timestamps | `-ts`, timestamps | encode with heads vs without |
|---|---|---|---|---|
| Nano, 5.5 s | 273 / 282 | 272 / 280 | 273 / 289 | 30 vs 25 / 31 vs 27 |
| Nano, 25.7 s | 792 / 845 | 783 / 833 | 808 / 854 | 97 vs 78 / 103 vs 83 |
| 2.0, 5.5 s | 473 / 501 | 478 / 497 | 491 / 514 | 137 vs 130 / 145 vs 137 |
| 2.0, 25.7 s | 1213 / 1234 | 1211 / 1225 | 1246 / 1255 | 363 vs 347 / 368 vs 350 |

The head cost in the encoder (+4-20 ms) is what every pass would pay had the
heads been extra outputs of `encode_<F>`, hence separate functions; the host
alignment adds 0.4-1.6 ms. Sizes: Nano +18 MB (448.7 -> 465.3 MB graph +
1.6 MB tokenizer), 2.0 +29 MB (2139.7 -> 2166.9 MB + 1.6 MB).

**Heads at palette8**, by measurement (torch, fp32 compute, Nano, 29 clips,
1942 word boundaries vs upstream fp32): none / palette8 / palette6 all have
median 0 and p95 0 ms outside Japanese (97-99 % exact); palette4 drops to 83 %
exact (p95 10 ms). +18 MB on Nano (heads ~14 MB + graphs + 1.6 MB tokenizer).

**Accuracy on device** (`Cohere2TimestampFixtureTests`, word start/end vs upstream
fp32 `align_word_timestamps`, 29 clips + 68 s English and 35 s Chinese long-form):
|start| and |end| errors in ms, median / p95 / max (share within 40 ms):

| | Nano | 2.0 |
|---|---|---|
| all (2330 / 2296 boundaries) | 0 / 5 / 990 (98 %) | 0 / 5 / 480 (99 %) |
| en (incl. 68 s long-form) | 0 / 10 / 100 (99 %) | 0 / 10 / 100 (99 %) |
| zh (incl. 35 s long-form) | 0 / 5 / 320 (98 %) | 0 / 5 / 480 (96 %) |
| ja | 0 / 160 / 240 (84 %) | 0 / 0 / 240 (99 %) |
| other 11 languages | 0 / 0-10 / <= 120, one 370 (pl), one 990 (vi) | 0 / 0-10 / <= 70 |

Long-form chunks differ from upstream's (LongForm cuts at the quietest gap,
upstream at 35 s), so a few seam words are not compared. Japanese is the outlier: forced alignment through unlikely
labels compares log-probs of -1000 to -4000, where fp16 resolves 1-4, so a few
near-tied tokens move by one or two 80 ms frames (fp16 rounding alone does this
in torch too).

```sh
python -m cohere2_convert.alignment reference --model nano   # upstream fixtures -> fixtures/cohere2-timestamps/
python -m cohere2_convert.alignment vectors                  # synthetic aligner test vectors
python -m cohere2_convert.alignment check --model nano --fixtures ../../fixtures/cohere2-timestamps/cohere2-nano-word-times.json \
    --heads-quantize palette8                                # torch wrapper + upstream aligner vs reference
```

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from `CohereLabs/cohere-transcribe-2.0-nano` /
  `CohereLabs/cohere-transcribe-2.0` (**Apache-2.0** upstream, © Cohere); retain
  the upstream license and attribution when redistributing.
