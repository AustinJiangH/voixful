# convert/granite-speech-5 — Granite Speech 5.0 2B → Core AI `.aimodel`

Converts **IBM Granite Speech 5.0 2B** (`ibm-granite/granite-speech-5.0-2b`,
Apache-2.0, Oct 2026) into a Core AI `.aimodel`. A third **SALM** backend
alongside Canary-Qwen and Qwen3-ASR: a 16-layer block-attention conformer encoder
→ 2-layer windowed Q-Former projector (10 Hz audio tokens) → dense **Granite** LLM
(granite-4.0-1b-base geometry: 40 layers, hidden 2048, GQA 16/4) with KV-cache
prefill + greedy AR decode.

## Why this model

- **~5.06 Open ASR Leaderboard WER** with **punctuation + capitalization**, and
  **multilingual**: English, French, German, Spanish, Portuguese, Japanese (the
  model card's list). Same size class as Granite NAR, but AR (written-form output).
- Speech translation (to/from English) uses the same graph with a different
  instruction — bundled as prompt ids for a follow-up (see below).

## `.aimodel` entrypoints (the detection + engine contract)

```
encode_<F>(audio [1, F*320] f32, length [1] i32) -> audio_embeds [1, ceil(F/15)*3, 2048]
embed_128(ids [1,128] i32)                         -> embeds [1,128,2048]     # prompt splice
prefill_g5_<L>(embeds [1,L,2048], last_idx [1])    -> token, k_out, v_out    # functional caches
step_granite5(tok [1], pos [1]) + k/v cache states -> token [1]              # AR step
```

`step_granite5` is the backend-detection key (distinct from Canary's `step_asr`
and Qwen3-ASR's `step_qwen3`). Windows default to F = 400 / 1000 / 1800 encoder
frames (8 / 20 / 36 s); each window has its own prefill bucket (160 / 256 / 416).
`granite5.json` (geometry, prompt ids, window table) and `tokens.json` (id →
base64 bytes for host byte-level BPE detokenize) are bundled inside the asset.

### Exactness notes

- `length` (real sample count) drives an in-graph padding mask — attention keys,
  the depthwise-conv input and the projector input are masked/zeroed past the
  real encoder length — so a padded window equals HF's unpadded forward on every
  real frame. The host writes torch.stft's reflect tail after the real samples and
  splices only the real `ceil(n_enc/15)*3` audio rows.
- YaRN rope cos/sin are taken from the HF rotary module (attention scaling
  included); `embedding_multiplier` 12, `attention_multiplier` 1/128,
  `residual_multiplier` 0.22 are applied in-graph; `logits_scaling` is skipped
  (argmax-invariant).
- `granite5_convert.parity` checks the fp32 wrappers against HF: audio embeds
  max |Δ| ≈ 5e-6 and **token-exact** transcripts on `fixtures/sample.wav` and the
  upstream `multilingual_sample.wav` (English + French, 25 s).

### `out_llm.safetensors` — not needed

The upstream repo's `out_llm.safetensors` (411 MB) is a single fp32
`Linear(1024 → 100353)` with bias — the encoder's **BPE CTC head** (the model card's
"two classification heads (characters and BPE units)"), used for IBM's
self-speculative decoding (CTC drafts verified by the LLM). It is not part of
`GraniteSpeechForConditionalGeneration`, and plain AR transcription does not use
it, so the converter skips it.

## Prompt

The model card's punctuated-ASR instruction in the Granite chat template:
`USER: <|audio|>transcribe the speech with proper punctuation and capitalization.\n ASSISTANT:`.
The language is auto-detected (no language-ID prompt needed for the six
languages). `granite5.json` also carries `extra_post_ids` for
`transcribe_raw` ("can you transcribe the speech into a written format?") and
`translate_en` ("translate the speech to English with proper punctuation and
capitalization.") — the engine does not drive them yet.

## Setup

Standalone — **do not share a venv** with the other granite convert dirs.

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate                # puts .venv/bin (ninja) on PATH for coreai_opt's kmeans JIT
uv pip install -e .
uv pip install --pre "coreai-opt>=0.2.1" "pydantic>=2.6,<2.10"
export TORCH_EXTENSIONS_DIR=$PWD/.venv/torch_extensions   # private JIT cache (shared one races)
```

## Run

> This section is the original (0.x) palette build. The shipped asset is `granite-speech-5.0-2b-v2.aimodel`; see [v2 graph](#v2-graph-the-whole-pass-in-two-dispatches---graph-v2).

```sh
python -m granite5_convert.reference --wav ../../fixtures/sample.wav       # HF ground truth
python -m granite5_convert.parity --wav ../../fixtures/sample.wav          # wrappers vs HF
python -m granite5_convert.convert --output granite-speech-5.0-2b-palette4.aimodel \
    [--windows 400,1000,1800] [--quantize palette4] [--llm-quantize palette4|palette6] \
    [--check-wav ../../fixtures/sample.wav]
```

`convert.py` palettizes the encoder+projector once (largest window) and the LLM
once, runs a pure-torch self-check on `--check-wav`, then exports. It refuses to
overwrite an existing output path.

## Compression & compute placement of the 0.x palette build (measured, M5 Pro)

**Compression.** Encoder+projector palette4; LLM chosen by accuracy (pure-torch
self-check of the palettized weights vs the fp32 HF reference):

| LLM | `fixtures/sample.wav` | `multilingual_sample.wav` (en+fr, 25 s) |
|---|---|---|
| palette4 | token-exact | same words; punctuation drift (2 extra commas, dropped quotes) |
| **palette6** (0.x asset) | token-exact | same words + quotes; 1 extra comma ("Dinarzade, la nuit suivante,") |

On-device (0.x asset) vs the fp32 HF reference: en fixture and a German
clip are exact; the en+fr sample has the one extra comma above; a Spanish clip
reads "vamos a probar" where HF says "vamos a aprobar" (the audio says
"probar"); a Japanese clip drops the final "。". CPU and ANE encoders give the
same output, so these come from palettization, not fp16 placement.

`lm_head` stays fp16 (coreai-opt skips it: 100353 rows don't fit the palette
group size), ~400 MB of the asset. Asset: **2093 MB** (`du -sm`).

**Placement.** The engine specializes the asset per placement kind
(`VOIXFUL_COMPUTE` encoder, `VOIXFUL_COMPUTE_DECODE` LLM); the 0.x defaults were **ANE for
both** (the v2 asset runs on the GPU), which coalesces to a single specialization.
After 0.7.1 every asset defaults to the GPU for both (the ANE aborts in MPSGraph
on macOS 27.3); `VOIXFUL_COMPUTE=ane` still selects it. 0.x measurements:

| | encode 5.5 s | encode 25 s | transcripts |
|---|---|---|---|
| encoder on **ANE** (default) | **124 ms** | **0.3–1.1 s** | identical to CPU on all 5 clips (en, en+fr, de, es, ja) |
| encoder on CPU | 392 ms | 6.1 s | reference |

Unlike Qwen3-ASR (whose audio tower flips argmax in fp16 on the ANE), this
encoder is fp16-safe on every clip tried. LLM on ANE: prefill ~135 ms (bucket
160) / ~265 ms (bucket 416), **~63 ms per AR step**. Warm pass on the 5.5 s
fixture ≈ 1.47 s. GPU placement was attempted but its first specialization did
not finish within several minutes on a contended machine — not measured.

Next speed levers (not done): an unrolled `step_granite5_x4` (Cohere's
`decode_x4` pattern) to amortize per-dispatch cost, and padding the vocab so
`lm_head` palettizes.

## v2 graph: the whole pass in two dispatches (`--graph v2`)

```sh
python -m granite5_convert.convert --graph v2 \
    --output ~/.cache/voixful/models/granite-speech-5.0-2b-v2.aimodel
```

`granite5_convert/fast.py`. Two functions per window (F = 400 / 1000 / 1800 encoder frames):

- `encode_<F>(audio [1, F*320] f32, length [1] i32) -> audio_embeds [1, R, 2048] f16` — same
  contract and padding masks as v1, rebuilt with the encoder recipe (fp16, q/kv fused, block
  attention as one SDPA with the Shaw term + key padding mask as the additive mask, 1x1 convs as
  Linears, BatchNorm folded, 0.5 FFN factor folded, Q-Former with SDPA; mel front-end and the
  mid-layer CTC softmax in fp32).
- `decode_g5_<F>(audio_embeds [1, R, 2048] f16, rows [1] i32) -> seq [360] i32, n [1] i32` — the
  prompt `[pre ids ; audio[:rows] ; post ids]` is spliced in-graph (an index gather, the token
  table inside the graph), prefilled in one causal pass, and decoded greedily by a torch
  `while_loop` (-> `coreai.while_`, run on the GPU) until `<|end_of_text|>`, 360 tokens or the
  engine's repetition guard (a period 1-3 cycle over the last 32 tokens). RoPE (YaRN, with the
  attention scaling) is computed in-graph from the position; the four query heads of a KV group
  attend as four query rows, so a step is a plain SDPA against the [L, 4, M, 128] f16 cache the
  loop carries (M = prompt + 360). RMSNorm accumulates in fp32. `Granite5Engine` replays the 0.x
  loop's stop rules over `seq[:n]` (`LoopDecode.replayGreedy`).

Weights: int8 with one scale per 32 input channels on every Linear (coreai-opt cannot trace
`while_loop`, so the LLM Linears are quantized on a loop-free one-step probe that shares them);
the token table, depthwise convs and norms stay fp16. The coreai-torch 0.4.4 loop-body fixes
are copied from convert/whisper (`_patch_branch_conversion`). Converting takes ~100 s.

Measured (M5 Pro, GPU, warm median of 10 after 2; FLEURS en_us rows 110 / 300 = 10.0 / 25.7 s;
mlx-audio 0.6.10 bf16 with `punctuate=True` — the same instruction — in the same session; the
GPU showed a ~14 % background load from another app's UI during both batches):

| asset | 10.0 s | 25.7 s | parity | size | peak footprint | cold load |
|---|---|---|---|---|---|---|
| palette4 (0.x, GPU) | 1787 ms | 3565 ms | 21/33 | 2079 MB | 2.1 GB | 180-250 s, ~58 GB peak RSS |
| **v2** | **310.3** | **612.3** | **30/33** | 2707 MB | 1.1 GB | 10 s |
| MLX bf16 | 594.3 | 1139.2 | | | | |

Split (25.7 s): encode 79 ms, prefill + 50 decode steps 533 ms in one dispatch (~9.5 ms per
step, process CPU ~40 ms per pass). Parity = text-identical to the upstream fp32 `generate`
(`reference.transcribe`) on 23 English FLEURS clips (incl. the two timing clips and
`fixtures/sample.wav`) + 10 fr/de/es/pt/ja clips; the published palette4 asset was run with its
default (ANE) placement. v2 misses: one comma ("countries and traffic"), one comma
("húmedas exprímalos"), 行為 -> 好意 (the palette4 asset has the same 好意). Eager fp16 with
fp16 weights matched the reference on the three clips checked (inferred: the misses come from int8 weights).

### One decode loop per asset (`--decode-windows largest`, the default since 2026-12-09)

The first v2 asset carried one `decode_g5_<F>` loop per window (three `while` loops). It crashed
MPSGraph (`GPU::WhileOpHandler` null dereference while initializing the loop ops) on 2 of ~110
stress loads — the first load after a fresh specialization and one load during a parity run, both
while several functions compiled at once — and a 3-loop Whisper asset crashed on every load in one
build of our tools and on none in another (COREAI-SPEED-PLAYBOOK.md, fourth pass). The asset now
carries `encode_400/1000/1800` and only `decode_g5_1800`; `Granite5Engine` zero-pads a smaller
window's audio rows to 360 (rows past `rows` are never attended). Parity 31/33 vs upstream fp32
on this pass's clip set (misses: one comma in es, 行為 -> 好意 in ja; the 3-loop asset: 30/33 on the
previous pass's clips — its run on this set crashed at load, see above). Warm pass 333-350 / 633-646 ms (10.0 / 25.7 s) vs 316-329 /
636-642 for the 3-loop asset in the same batch (the 10 s clip now prefills the 36 s prompt
bucket); peak footprint 0.82 GB (1.12). Load stress: see the playbook.

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from `ibm-granite/granite-speech-5.0-2b`
  (**Apache-2.0** upstream); retain the upstream license + attribution when
  redistributing.
