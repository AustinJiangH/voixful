# convert/qwen3-asr — Qwen3-ASR 0.6B/1.7B → Core AI `.aimodel`

Converts **Alibaba/Qwen Qwen3-ASR** (`Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B`)
into a Core AI `.aimodel`. This is a second **SALM** (Speech-Augmented Language
Model) backend alongside Canary-Qwen — an audio encoder feeding a **Qwen3** LLM
decoder — but multilingual (52 languages/dialects, with built-in language ID) and
available in two small sizes. Pure ASR: unlike Canary there is **no** second
formatting pass.

> **Status: both sizes converted, validated on-device and published.** The shipped
> assets are `qwen3-asr-0.6b-v2.aimodel` (981 MB) and `qwen3-asr-1.7b-v2.aimodel`
> (2438 MB), built with the [v4 graph](#v4-graph---graph-v4-same-contract-as-v3-fewer-kernels-and-fewer-head-bytes--shipped-as-id-v2aimodel-2026-12-10-seventh-pass)
> and int8 weights; they run on the GPU and are on Hugging Face as
> `AustinJiangH/voixful-qwen3-asr-0.6b` / `-1.7b`.
>
> The table and the sections up to "v2 graph" below describe the original (0.x) palette
> builds, which ran the encoder on the CPU and the decoder on the ANE:

| Asset | Palette | Size | Warm pass (5.5 s clip) | Fixture |
|---|---|---|---|---|
| `qwen3-asr-0.6b-palette4.aimodel` | enc 4-bit / dec 6-bit | 533 MB | **~1.6 s** (encode 0.36 s CPU + prefill 0.09 s + 23 × ~49 ms steps, ANE) | exact |
| `qwen3-asr-1.7b-palette4.aimodel` | enc 4-bit / dec 6-bit | 1404 MB | **~2.1–2.5 s** (encode ~0.4 s CPU + prefill 0.21 s + 23 × 65–79 ms steps, ANE) | exact |

## Why this model

- **Multilingual small tier.** It fills Voixful's gap between the English-only
  small models (Nemotron, Parakeet v2, Canary) and the heavier 2B+ multilingual
  models (Cohere). Qwen3-ASR-1.7B is competitive with top commercial APIs, and the
  0.6B variant is the family's best accuracy/efficiency trade-off.
- **SALM architecture.** It reuses the audio-encoder → Qwen3-decoder →
  KV-cache prefill/step shape that the Canary backend already exercises.

## One converter, two sizes

The sizes differ only in width. Every geometry number is read from the checkpoint
config, both by the exporter (`models.py`) and by the engine (via `qwen3_asr.json`),
so no code path is size-specific:

| | 0.6B | 1.7B |
|---|---|---|
| text `hidden_size` / `intermediate_size` | 1024 / 3072 | 2048 / 6144 |
| text layers / heads / KV heads / head_dim | 28 / 16 / 8 / 128 | 28 / 16 / 8 / 128 (same) |
| audio `d_model` / layers / heads / FFN | 896 / 18 / 14 / 3584 | 1024 / 24 / 16 / 4096 |
| audio `output_dim` (= text hidden) | 1024 | 2048 |
| tied `embed_tokens` / `lm_head`, vocab | yes, 151936 | yes, 151936 |

The KV cache (`[28, 1, 8, 1024, 128]` fp16, about 59 MB each for K and V) is
identical across the two sizes. Only the `hidden`-wide embeds and weights grow.

## `.aimodel` entrypoints (the detection + engine contract)

The Swift engine (`Sources/VoixfulEngine/Qwen3ASR/Qwen3ASREngine.swift`) and the
backend detector (`step_qwen3` is the classification key) expect:

```
encode_3000(mel [1,128,3000] + length) -> audio_embeds [1, 390, hidden]
embed_256(token ids [1,256])           -> embeds [1,256,hidden]   # prompt splice
prefill_asr_448(embeds + last_idx)     -> first token + k_out/v_out (functional)
step_qwen3(tok, pos; k_cache/v_cache)  -> next token              # one AR step
```

The `step_qwen3` name is deliberately distinct from Canary's `step_asr`, so the two
SALM backends are told apart by function signature alone. `qwen3_asr.json` (model
id, prompt template ids, eos, geometry, window + bucket table) and `tokens.json`
(id → base64 bytes for host detokenize) are bundled **inside** the `.aimodel` dir,
so the asset is self-contained.

## Setup

Standalone, like the other convert dirs — **do not share a venv**.

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate                # must be ACTIVE: coreai_opt JIT-builds a
                                         # C++ ext and needs `ninja` on PATH
uv pip install -e .                      # qwen-asr (pins transformers 4.57.6), torch<2.14, coreai-torch, ninja
uv pip install --pre "coreai-opt>=0.2.1" # required for the --quantize path
uv pip install "pydantic>=2.6,<2.10"
```

`reference.py` imports Qwen's `qwen_asr` package to register the checkpoint's
`thinker.*` config/model/processor with `Auto*`. Stock transformers cannot load the
published checkpoints.

## Convert

```sh
# 0.6B (the default --model)
python -m qwen3_asr_convert.convert \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-0.6b-palette4.aimodel \
    --quantize palette4 --check-wav ../../fixtures/sample.wav

# 1.7B
python -m qwen3_asr_convert.convert --model Qwen/Qwen3-ASR-1.7B \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-1.7b-palette4.aimodel \
    --quantize palette4
```

Options: `--windows 3000` (one fixed 30 s Whisper window),
`--quantize none|palette4|palette6` (audio encoder), and
`--decoder-quantize auto|none|palette4|palette6`. With `auto`, palette4 is floored
at palette6 for the decoder; see below.

Write each build to a **new** path. Overwriting an `.aimodel` in place leaves a
stale `~/Library/Caches/coreai-cache` specialization (ENOENT or garbage decode).

**Resources (1.7B, measured):** about 6.5 min wall time with an 18.5 GB peak RSS
without `--check-wav`. The 0.6B also takes about 6.3 min, but **with** `--check-wav` it peaked at 48.9 GB RSS.
`--check-wav` runs the palettized model eagerly in torch as a self-check. That is
workable for the 0.6B (it reproduces the reference transcript), but on the 1.7B it ran past 60 GB of RSS + swap on a 64 GB
machine and had to be killed. For the 1.7B, skip it and validate on-device instead
(`voixful transcribe`, or the gated `BackendIntegrationTests/testQwen3ASRTranscribes`).

## Palette scheme of the 0.x assets: 4-bit encoder, 6-bit decoder (both sizes)

Measured with the torch reference path (`fixtures/sample.wav`):

| 1.7B variant | transcript |
|---|---|
| fp32 | "The quick brown fox … This is **the** test of the speech recognition system." |
| enc palette4 + dec fp32 | "The quick brown fox … This is **a** test of the speech recognition system." |
| enc palette4 + dec **palette4** | **collapses**: emits `.\n` until the token cap |
| enc palette4 + dec palette6 (0.x asset) | "The quick brown fox jumps over the lazy dog. This is a test of the speech recognition system." (on-device) |

The 4-bit decoder collapse is **not** a small-model artifact. The 0.6B and the 1.7B
decoders both fail at 4-bit, so `--decoder-quantize auto` floors the decoder at
palette6 for both sizes. Keeping the tied `embed_tokens`/`lm_head` at full precision
was tried on the 0.6B. It did not fix the ANE accuracy issue (that one is an fp16
encoder-compute effect, below) and doubled the asset, so it is not used.

## Compute placement & accuracy of the 0.x assets (measured, M5 Pro)

The engine specializes the asset twice (an encoder instance and a decoder instance;
Core AI has no per-function options API). The **default is encode→CPU,
decode→ANE**. Override with `VOIXFUL_COMPUTE` (encoder) and
`VOIXFUL_COMPUTE_DECODE` (decoder). If both resolve to the same unit, the two
instances coalesce.

**1.7B** (warm second pass in one process, release build, `QWEN3_TRACE=1`):

| encode / decode | encode | prefill | per step | warm pass | transcript |
|---|---|---|---|---|---|
| **CPU / ANE (default)** | 0.39–0.42 s | 0.21 s | 65–79 ms | **2.11–2.46 s** | exact |
| CPU / GPU | 0.38–0.43 s | 0.21–0.26 s | 66–80 ms | 2.11–2.29 s | exact |
| CPU / CPU | 0.39–0.48 s | 0.81 s | 179–182 ms | 5.32–5.47 s | exact |
| ANE / ANE, GPU / GPU, ANE / CPU | 74 ms warm (but ~4 s on a cold process) | — | — | — | **empty** (language tag, then EOS) |

- **The encoder must stay on CPU.** On ANE/GPU, fp16 compute in the 24-layer audio
  tower is worse than on the 0.6B. The 0.6B only flipped a few words; on the 1.7B
  the transcript disappears entirely. (Warm ANE encode is fast, 53–74 ms, so the
  ~0.4 s CPU encode is purely an accuracy cost.)
- **Decode on ANE vs. GPU is a wash.** The two were within run-to-run noise on a
  machine shared with two other converters. ANE stays the default: it matches the
  0.6B and leaves the GPU free. CPU decode is about 2.3× slower.
- A single-shot CLI run reports a larger `asr=` figure (about 5 s) because it pays
  the decode functions' one-time `loadFunction` on every process. The warm number
  above is the per-utterance cost in a long-lived session (`prepare()` prewarm hides
  the load).
- The first pass after a cleared `coreai-cache` re-specializes (tens of seconds on
  ANE). It is one-time.

**0.6B** (same method, reconverted 2026-12 with this exporter as a regression check):

| encode / decode | encode | prefill | per step | warm pass | transcript |
|---|---|---|---|---|---|
| **CPU / ANE (default)** | 0.36 s | 0.09 s | 49 ms | **1.58 s** | exact |
| CPU / GPU | 0.34 s | 0.09 s | 49 ms | 1.56 s | exact |
| CPU / CPU | 0.33 s | 0.32 s | 146 ms | 3.99 s | exact |
| ANE / ANE | 0.05 s | 0.08 s | 48 ms | 1.20 s | **wrong**: "This is *the death of the* recognition system." |

The 0.6B's earlier figure of about 2.75 s for a single-shot CLI run included the
one-time function load. The warm session-style pass is about 1.6 s.

The remaining decode cost is the per-token AR dispatch floor (about 70–80 ms/step
on the 1.7B). A `step_qwen3_x4`-style unroll (like Cohere's `decode_x4`) is the
next speed lever and would need matching exporter + engine work.

## v2 graph (`--graph v2`): exact encoder, whole decode in one loop — NOT shipped

```sh
python -m qwen3_asr_convert.convert --graph v2 --model Qwen/Qwen3-ASR-0.6B \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-0.6b-v2.aimodel
```

`qwen3_asr_convert/fast.py`; windows 1200 / 2000 / 3000 mel frames (12 / 20 / 30 s):

- `encode_<W>(mel [1, 128, W] f32, mel_length [1] i32) -> audio_embeds [1, S, hidden] f16`
- `decode_q3_<W>(audio_embeds, rows [1] i32) -> seq [400] i32, n [1] i32` — prompt splice,
  one prefill, then the greedy decode as an in-graph `while_loop` (stops at `<|im_end|>` or
  `<|endoftext|>`, 400 tokens, or the engine's repetition guard). `Qwen3ASREngine` takes this
  path when `qwen3_asr.json` says `"graph": "v2"` and defaults both functions to the GPU.

**Why the published assets transcribe the FLEURS clips wrong.** Reproduced through the
`voixful` CLI: the published 0.6B gives a hallucinated sentence for the 10.0 s clip and nothing
for the 25.7 s clip, the 1.7B nothing (default CPU/ANE placement) or a different hallucination
(GPU); 2/49 and 1/49 clips text-identical to upstream fp32. The 0.x encoder graph
(`models.Qwen3ASRAudioEncoderForCoreAI`) departs from upstream three ways, independent of
precision (fp32 torch, max |Δ| 0.12 against outputs of magnitude 0.11 on the 10 s clip):
1. sinusoid positions 0..S-1 over the whole window; upstream restarts them at 0 in every
   100-frame chunk (`positional_embedding[:13]` per chunk);
2. 104-token block-local attention; upstream's transformers backend ignores `cu_seqlens` under
   sdpa/eager and attends over all real tokens (only flash-attention / vLLM is block-local);
3. the clip is padded to 30 s and all 390 audio rows are spliced into the prompt (a 10 s clip
   brings 20 s of padding rows), the padded mel frames are the log-mel of silence instead of
   upstream's zeros.
With all three fixed the static graph matches the real tower to 3e-6 (fp32). The "fp16 flips
words" of the README above is not an fp16 overflow: in fp16 (MPS) the largest activation is
~45 and fp16 vs fp32 differs by 1e-3 on outputs of 0.16, for the old graph and the fixed one
alike (inferred: the wrong encoding left the decoder with thin argmax margins, so any
numeric change flipped words). The v2 encoder runs in fp16 on the GPU.

Measured (M5 Pro, GPU, warm median of 10 after 2; FLEURS en_us rows 110 / 300; mlx-audio 0.6.10
in the same session; another app kept the GPU 15–40 % busy during this batch, so absolute
numbers are a few percent high on both sides):

| model | published (CPU enc / ANE dec) | v2 | MLX 6-bit | MLX 4-bit | parity v2 (published) | size v2 (published) | peak footprint v2 (published) |
|---|---|---|---|---|---|---|---|
| 0.6B | wrong text | 163.4 / 320.4 ms | **133.7 / 251.5** | 124.7 / 218.0 | 41/49 (2/49) | 961 MB (533) | 1.35 GB (2.29) |
| 1.7B | empty text | 333.7 / 620.6 ms | **277.1 / 506.5** | 213.0 / 391.4 | 44/49 (1/49) | 2391 MB (1404) | 1.45 GB (4.49) |

Parity = text-identical to upstream `Qwen3ASRModel.transcribe` (fp32, CPU, language auto) on
23 English FLEURS clips + `fixtures/sample.wav` + 26 clips in 13 other languages. Eager fp16
with fp16 weights: 47/49 (0.6B). int4-b32 decoder layers: 16/49 (0.6B, 149 / 287 ms) — rejected.
Cold load: v2 5–8 s (published 21–27 s). Sizes are 1.8x / 1.7x the published palette assets
(int8 instead of palette4/6).

Not shipped: slower than MLX. Where a 0.6B step goes (fixed 400-step microbenchmarks,
4.68 ms/step before the split attention): MLP 1.05 ms (~254 GB/s on its int8 weights), attention
0.92, q/k/v + o GEMVs with the norms and RoPE ~1.35, lm_head + argmax over 151,936 rows 0.55,
embedding / cache update / loop bookkeeping 0.77. Applied: attention over [prompt | generated |
own row] without concatenating caches and only the generated rows loop-carried (25.7 s decode
352 -> 294 ms), q and k heads normalized and rotated as one block (−0.16 ms/step). Tried
without gain: an `rms_norm` composite (custom op + `register_torch_lowering`, which does
convert inside loop bodies). Crashed MPSGraph at load: a loop carrying per-layer caches
(59 values). Remaining gap ~1 ms per step on 0.6B (MLX's fused rms_norm / rope /
sdpa_vector / qmv kernels; ours are ~40 small kernels per layer).

### Re-measured 2026-12-09 (fourth pass) — still not shipped

Warm median ms (10.0 / 25.7 s), alternating with MLX (mlx-audio 0.6.10), two rounds:
0.6B v2 169.5-170.0 / 333.7-334.4 vs MLX 4-bit 121.7-122.5 / 206.8-207.9, 6-bit 128.9-129.2 /
238.2-238.9, 8-bit 159.0 / 261.6; 1.7B v2 346.1-346.4 / 619.2-629.3 vs 4-bit 219.6-221.2 /
395.4-398.1, 6-bit 283.0-283.2 / 495.9-499.9, 8-bit 330.0 / 577.9. Parity on the 49-clip set
(text-identical to upstream `Qwen3ASRModel.transcribe`, fp32 CPU, language auto): v2 0.6B 42/49,
1.7B 46/49; published palette assets 3/49 and 1/49; mlx-audio 0.6B 4-bit 15, 6-bit 27, 8-bit 28;
1.7B 4-bit 21, 6-bit 32, 8-bit 33 (inferred: mlx-audio's pipeline differs from upstream beyond
quantization, since even 8-bit misses ~40 %). Load stress: 0/61 crashes for each v2 asset, but they
carry three loop functions, which the playbook's fourth-pass rule now forbids for wired assets.
The gap to the fastest MLX build (4-bit) is ~45 % on the 0.6B; the custom-Metal-attention route
that closed Whisper's gap was not applied here (not enough time this pass).

## v3 graph (`--graph v3`): right-sized prefill, one two-level decode loop — shipped as `<id>-v2.aimodel` with int8 weights (2026-12-10), then replaced by the v4 graph

**Shipped on 2026-12-10 until v4 replaced it: int8 everywhere** (accuracy first — the int4 builds below lost too much
parity; rule: a wired build must be text-identical to upstream on at least as many clips as our int8
build minus one):

```sh
python -m qwen3_asr_convert.convert --graph v3 --model Qwen/Qwen3-ASR-0.6B --windows 1200,2000,3000 \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-0.6b-v2.aimodel
python -m qwen3_asr_convert.convert --graph v3 --model Qwen/Qwen3-ASR-1.7B \
    --windows 1200,1600,2000,2400,2700,3000 \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-1.7b-v2.aimodel          # ~72 s, 18.5 GB peak RSS
```

Every build tried on 2026-12-10 (parity = text-identical to upstream fp32 `transcribe` on the 49-clip
set: 23 English FLEURS clips incl. rows 110 / 300 and `fixtures/sample.wav`, 26 FLEURS clips in 13
languages; warm median ms 10.0 / 25.7 s, other apps holding the GPU at 86–97 % "Device Utilization",
A B A B against mlx-audio 0.6.10):

| build | 0.6B parity | 0.6B ms | 1.7B parity | 1.7B ms |
|---|---|---|---|---|
| **int8 (shipped)** | **41/49** | 131 / 255–256 | **44/49** | 297–299 / 519–529 |
| int8 + lm_head int4 GPTQ (`--head4`) | 34/49 | 124 / 243 | | |
| int8 + MLP down int4 GPTQ (`--llm4 down`) | 24/49 | 140 / 246 | | |
| int8, inner-loop block 8 / 40 rows (default 16) | | 132 / 257, 132 / 257 | | |
| int4 GPTQ everywhere (the previously wired build) | 16/49 | 99–100 / 202–203 | 26/49 | 202–204 / 354–358 |
| MLX 4-bit | 10/49 | 125–126 / 220–222 | 18/49 | 217–218 / 392–396 |
| MLX 6-bit | 23/49 | 133 / 243–247 | 33/49 | 275–276 / 494–502 |
| MLX 8-bit | 25/49 | 158–159 / 272–275 | 33/49 | 323–324 / 577–580 |

The int8 builds are the most accurate builds on either side by far and faster than MLX 8-bit, but
slower than MLX 4-bit (both sizes) and 6-bit (1.7B; 0.6B on the 25.7 s clip). Sizes 960 / 2399 MB
(int4: 676 / 1573), peak footprint 1.35 / 2.2 GB (int4 1.35 / 2.2), engine init 37 ms (functions
load on the first pass: fresh specialization 3.2 / 7.0 s, int4 4.3 / 9.0 s). Load stress (MPSGraph
`WhileOpHandler` rule): 10 fresh + 50 cached loads in a bench binary and in the `voixful` CLI, 0/240
crashes. Transcripts of every clip any build gets wrong: `~/repos/voixful-models/parity-results/`.
The int4 assets are kept outside `2026-12/` (`2026-12-int4-not-wired/`). `--hess-cache` stores the
GPTQ calibration Hessians so int4 variants can be screened without recomputing them.

Previous int4 recipe (not shipped any more):

```sh
# 0.6B (windows 12 / 20 / 30 s)
python -m qwen3_asr_convert.convert --graph v3 --model Qwen/Qwen3-ASR-0.6B \
    --llm4 all --head4 --round4 gptq --calib calib.txt \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-0.6b-v2.aimodel
# 1.7B (windows 12 / 16 / 20 / 24 / 27 / 30 s: its prefill is compute-bound, so finer windows pay)
python -m qwen3_asr_convert.convert --graph v3 --model Qwen/Qwen3-ASR-1.7B \
    --windows 1200,1600,2000,2400,2700,3000 --llm4 all --head4 --round4 gptq --calib calib.txt \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-1.7b-v2.aimodel
```

`calib.txt` lists one wav per line. The shipped assets used 36 clips, none of them in the parity set:
FLEURS `en_us` test rows 3, 26, 49, … (every 23rd row, 4–28 s, skipping parity rows; 12 clips) and
three FLEURS validation clips (rows 0, 37, 74, … that are 4–28 s) for each of `cmn_hans_cn`, `de_de`,
`ja_jp`, `fr_fr`, `es_419`, `ar_eg`, `ko_kr`, `vi_vn`. Conversion: 0.6B ~15 min, 1.7B ~8 min after
the calibration transcripts, 42 GB peak RSS for the 1.7B.

`qwen3_asr_convert/fast3.py` (encoder unchanged from v2):

- `encode_<W>` as v2; `prefill_q3_<W>(audio_embeds, rows) -> first [1] i32, plen [1] i32,
  kv [2, L, KV, BMAX, D] f16`: the prompt for window W only (a 10 s clip prefills 171 rows, not
  405), its K/V zero-padded to the largest window's prompt length.
- `decode_q3(first, plen, kv) -> seq [400] i32, n [1] i32`: the asset's ONLY loop function (the
  MPSGraph `WhileOpHandler` load crash rule), shared by every window. Two nested while loops: an
  outer loop over blocks of 16 steps carries the generated cache `[2, L, KV, 416, D]`; the inner
  loop carries only a `[2, L, KV, 16, D]` block, which the outer loop writes into the cache once
  per block. A loop-carried tensor is copied every time the body rewrites it (0.6B: 0.52 ms/step
  between 100 and 400 carried rows, ~1.7 µs per row), so the per-step copy shrinks 25x.
- Self-attention: one custom Metal kernel per layer (1024 threads per query head, GQA 16/8,
  D 128) reading the valid prompt rows (< plen), generated rows (< n - 1), block rows and the
  step's own row in place — no slicing, masking or concatenation.
- Weights: audio tower int8-b32; LLM Linears and lm_head int4 with one fp16 scale per 32 input
  channels; embedding rows int8. coreai-torch 0.4.4 packs int4 only for top-level weights; inside
  a while-loop body they stayed int8 bytes (no speedup) until `fast._patch_subbyte_in_loops`
  (0.6B 300-step loop 4.17 -> 3.26 ms/step). Rounding: `--round4 gptq` (`gptq.py`: Hessians of every
  Linear input from the fp32 upstream model transcribing the calibration clips, GPTQ error feedback
  column by column, per-32-column scale picked by a squared-error search).
- The engine takes this path when `qwen3_asr.json` says `"graph": "v3"`.

Measured (M5 Pro, GPU, warm median of 10 after 2, alternating with mlx-audio 0.6.10 A B A B, two
rounds, "Device Utilization %" 0–44 % from other apps before the batches):

| | v3 int4 GPTQ (briefly shipped, replaced) | MLX 4-bit | MLX 6-bit | MLX 8-bit | v2 (int8, unshipped; timing and parity from the fourth pass) | published palette |
|---|---|---|---|---|---|---|
| 0.6B, 10.0 s / 25.7 s | **99–103 / 202–212 ms** | 124–130 / 218–230 | 137–140 / 251–253 | 158–160 / 281 | 170 / 334 | wrong text |
| 1.7B, 10.0 s / 25.7 s | **199–200 / 348 ms** | 213 / 385 | 286 / 498–523 | 333–347 / 622–634 | 346 / 619–629 | empty text |
| parity 0.6B / 1.7B | 20/49 / 31/49 | 16 / 25 | 27 / 35 | 27 / 34 | 42 / 46 (earlier 49-clip set; int8 fake-quant on this set: 43 for the 0.6B) | 2 / 1 |
| size 0.6B / 1.7B | 676 / 1573 MB | | | | 961 / 2391 | 533 / 1404 |
| peak footprint | 1.2 / 2.0 GB | | | | 1.0 / 1.0 | 1.9 / 2.0 (fresh 2.2 / 4.3) |
| cold load + first 5.5 s pass, cached / fresh | 0.8 / 4.6 s; 0.8 / 7.6 s | | | | 1.1 / 6.5; 2.1 / 9.5 | 5.7 / 14.7; 6.3 / 32.6 |

Parity = text-identical to upstream `Qwen3ASRModel.transcribe` (fp32, CPU, language auto) on 23
English clips (FLEURS `en_us` test rows 110, 300 + 20 more of 4–28 s, `fixtures/sample.wav`) and
the 26 FLEURS clips in 13 languages of the Cohere 2 test set. Load stress: 0 crashes in 10 fresh +
50 cached loads in each of two binaries (a bench tool and the `voixful` CLI) for each asset.

Where a 0.6B step goes (int4, single-level loop, 300 forced steps, ~3.6 ms/step on a partly busy
GPU; ablations): MLP 0.91 ms, attention 0.57 (almost all of it the switch between MPSGraph ops and
a custom kernel: a kernel that only copies q costs the same, a second chained custom kernel adds
~0–6 µs), lm_head 0.32, input RMSNorms 0.13, q/k norms 0.11, RoPE 0.10, the rest (q/k/v and o
GEMVs, embedding, cache update, loop) ~1.5. The two-level loop then brought the same benchmark to
2.8 ms/step. int4 accuracy (0.6B, parity): round-to-nearest 17–18/49, squared-error scale search 18,
GPTQ 20, int8 42–43; 16-column blocks no better; int8 lm_head +1; int8 in the first or the last four
layers +2 each (fake-quant screens on CPU) — the int8 layers would cost most of the 25.7 s margin
over MLX 4-bit, so the int4 builds (since replaced by int8) were int4 throughout. Tried without gain: custom int8 GEMV
kernels with the RMSNorm / SwiGLU / residual fused (MLP no faster than MPSGraph's; with q/k/v and
o as custom GEMVs too, specialization ran > 150 s in MPSGraph's MemrefDeallocationPass); asymmetric
int4 (uint4 + zero point: 1.6x slower than int8).

## v4 graph (`--graph v4`): same contract as v3, fewer kernels and fewer head bytes — shipped as `<id>-v2.aimodel` (2026-12-10, seventh pass)

```sh
python -m qwen3_asr_convert.convert --graph v4 --model Qwen/Qwen3-ASR-0.6B \
    --windows 1200,1600,2000,2400,2700,3000 --llm-block 64 --loop-opts fattn --head2 256 \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-0.6b-v2.aimodel
python -m qwen3_asr_convert.convert --graph v4 --model Qwen/Qwen3-ASR-1.7B \
    --windows 1200,1600,2000,2400,2700,3000 --llm-block 32 --loop-opts fattn --head2 256 \
    --output ~/repos/voixful-models/2026-12/qwen3-asr-1.7b-v2.aimodel          # ~90 s, 20.7 GB peak RSS
```

`qwen3_asr_convert/fast4.py`. Functions and engine contract are v3's (`encode_<W>`, `prefill_q3_<W>`, ONE
`decode_q3` loop); the manifest says `"graph": "v4"` and the engine treats it as v3. All weights stay int8.

- **`fattn`**: the step's q/k RMSNorm and RoPE run inside the attention kernel (input: the raw qkv GEMV
  row; output: o plus the step's own normed/rotated k and v rows). Still one custom kernel per layer.
- **`--head2 K`**: exact two-stage lm_head argmax. The int8 head rows q (the tied int8 embedding table,
  one scale s per 32 channels) split exactly into q = 16·hi + lo + 8 with hi, lo int4. P = (16s·hi)·x +
  8·Σ_b s_b·Σx_b (an int4 GEMV + a [V,32] scale GEMV) and |R| = |(s·lo)·x| ≤ B_r = Σ_b ||s_b·lo_rb||·||x_b||
  (per-32-channel Cauchy–Schwarz, a constant [V,32] table); U = P + B bounds every logit. The K rows of
  largest U get exact int8 logits from the embedding rows; the best is accepted when it beats the
  (K+1)-th U by 0.25 (fp16 rounding), otherwise a `torch.cond` computes P + R for every row. On CPU
  replay of 940 decode steps the certificate held on 97 % of steps (K = 256; K = 64: 90 %; a per-row bound
  instead of per-block: 93 % / 87 %). A build with the fallback forced on every step gave the same 49
  transcripts as the certified build.
- **`--llm-block`**: input channels per int8 scale in the decoder Linears (v3: 32). 64 on the 0.6B
  (parity 42 vs 43 at 32); the 1.7B keeps 32 (64 gave 41/49, below the rule).
- 0.6B windows 12/16/20/24/27/30 s (v3: 12/20/30).

Measured (M5 Pro, GPU; warm median of 10 after 2; A B A B against mlx-audio 0.6.10, two rounds; other
apps held "Device Utilization" at 80–98 % before every batch):

| | v4 (shipped) | v3 int8 (previous) | MLX 4-bit | MLX 6-bit | MLX 8-bit |
|---|---|---|---|---|---|
| 0.6B 10.0 s | **120.7–128.1** | 130.3–137.8 | 126.7–136.0 | 134.1–144.8 | 159.2–173.8 |
| 0.6B 25.7 s | 232.7–243.3 | 255.1–267.8 | **221.9–237.2** | 245.0–262.6 | 273.9–292.5 |
| 1.7B 10.0 s | 280.0–284.4 | 296.6–302.3 | **217.0–226.7** | 273.4–284.4 | 316.5–332.5 |
| 1.7B 25.7 s | 497.2–497.7 | 521.0–538.8 | **392.6–408.6** | 489.2–521.3 | 565.3–585.6 |
| parity 0.6B / 1.7B (this pass's set) | 42 / 45 | 42 / 44 | 10 / 18 | 23 / 33 | 25 / 33 (sixth pass) |

Every build tried this pass (0.6B unless noted; ms/step = 200 forced loop steps, prompt 171 rows):

| build | ms/step | parity /49 |
|---|---|---|
| v3 int8 loop (wired before) | 3.50 | 42 |
| fattn | 3.31 | 42 |
| int8 block 64 / 128 | 3.43 / 3.39 | — / 40 |
| fattn + block 128 | 3.20 | 40 |
| fattn + head2 (head re-quantized |q| ≤ 119) | — | 37 |
| fattn + head2 (exact nibbles of the int8 head) | fast path −0.15, fallback +0.25 | 43 (fallback forced: same 49 transcripts) |
| + six windows | — | 43 |
| + block 64 (**shipped 0.6B**) | — | 42 |
| 1.7B fattn / + head2 (**shipped 1.7B**) / + block 64 | — | 45 / 45 / 41 |
| attention without a custom kernel (MPSGraph matmuls over the 4 row sets) | 5.11 | — |
| attention kernel with one key row per thread (no simd_sum) | +0.10 | — |
| 6-bit weights as int4 + int2 GEMV pairs (all Linears) | 4.38 (int8 3.76, same batch) | — |
| native uint6 (`torch.uint6`) | coreai backend refuses the dtype | — |

Where the v3 step went (ablations, 200 steps, 3.50 ms/step): lm_head + argmax 0.65 (166 MB at ~255 GB/s),
MLP 1.22, attention kernel incl. the MPSGraph↔custom-kernel switch 0.40 (prompt 20 → 400 rows: +0.22),
o GEMV 0.25, q/k norms 0.13, RoPE 0.14, input norms 0.03 + 0.07, embedding 0.04, the K/V block scatter
and the outer fold ~0, loop bookkeeping ~0.1; by subtraction the qkv GEMV ~0.48. The old "rest ~1.5 ms"
is the qkv and o GEMVs (176 MB per step) plus ~0.15 ms of embedding / RoPE angles / token bookkeeping:
weight bandwidth, not overhead. Total weight bytes per 0.6B step ≈ 633 MB → ~180 GB/s end to end.

1.7B bandwidth: 1.41 G decoder weights + 311 M head → ~1.83 GB per step in int8 with scales (v4 fast
head path ~1.71 GB); measured ~7.0–7.6 ms/step (trace and batch split) ⇒ ~225–245 GB/s. MLX 4-bit (4.5 bits incl. group scales/biases)
reads ~0.97 GB, ~4.7 ms/step (from its enc+prefill+1-token split); MLX 8-bit ~7.9 ms. The decode is
memory-bound, so int8 cannot reach 4-bit speed (inferred floor at the measured bandwidth: ≥ 7 ms/step).

int4 sensitivity screen (CPU teacher-forced fake quant over the 49 reference sequences — a clip is
text-identical under greedy decoding iff every teacher-forced argmax matches — int8 base 46/49 for the
1.7B, 41/49 for the 0.6B; int4 = per-32 symmetric with squared-error scale search): 1.7B head 34;
gate_up layers 0–6 / 7–13 / 14–20 / 21–27: 29 / 43 / 38 / 40; down 36 / 40 / 38 / 35; qkv 33 / 39 / 28 / 36;
o 40 / 43 / 40 / 44; gate_up in fours 0–3 … 24–27: 35 / 39 / 40 / 44 / 37 / 38 / 41. 0.6B: down (all
layers) 21, head 28, gate_up layers 0–3 alone 30. Every placement big enough to matter costs ≥ 3 clips
on CPU (device parity sits 1 below CPU), so no int4 placement was built.

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from `Qwen/Qwen3-ASR-*` (**Apache-2.0** upstream);
  retain the upstream license + attribution when redistributing.
