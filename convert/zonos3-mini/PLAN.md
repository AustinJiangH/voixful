# ZONOS3-Mini TTS — implementation plan

First text-to-speech model in Voixful. Upstream: `Zyphra/ZONOS3-Mini` (HF, weights
Apache-2.0) and `github.com/Zyphra/ZONOS3-Mini` (code MIT). This plan was written
from the upstream reference implementation (`model/src/zonos3/reference/lm.py`,
`synth.py`), `docs/tts_architecture.md`, `lm/zonos3_mini/params.json`, and the
ggml / MLX port READMEs. Delete this file once the README replaces it.

## 1. Scope

**v1 (this work):** text → 44.1 kHz speech with one of the 27 stock voices, language
selection, streamed audio chunks, host-side sampling with upstream defaults and a
seed, the three condition rows (default "unknown"; speaking rate selectable).

**Not in v1 (document as follow-ups, do not build):** cloning from a reference clip
(needs `zac-encoder` 4 GB + SSL teacher 1.5 GB + speaker encoder), speaker CFG twin
pass, activation steering / emotion / word-level control (LACI), speech editing,
accents, the Rust text normalizer (text is used as written, as upstream does without
it), the `full_mr` decoder head.

## 2. The model, as it must be exported

Numbers from `params.json` and `reference/lm.py`.

| Part | Facts |
|---|---|
| Rows | Each sequence row = 10 audio-codebook ids + 1 text id; embeddings summed (`multi_embedder`: 10 tables of 4098 + 1 text table), then parameter-free RMSNorm. |
| Prompt | speaker row (192-d embedding → `speaker_projection` → replaces that row), 3 condition rows (tables of 10/10/30 buckets + unknown), text rows `[2] + (ids+4) + [3]` with audio columns = `audio_pad_id` 4097, then 3 sheared silence-prefill frames (`registries/silence_frame_*.json`). Exact layout: `zonos3/tts/prompt.py` (`TTSPromptBuilder`) — port it, don't re-derive. |
| Backbone | 11 layers, dim 1024. Layer `l` is global attention when `(l+1) % 4 == 0` (layers 3, 7), else Gated DeltaNet (9 layers). |
| Full AttnRes | Before every sub-layer the input is a softmax-weighted mix over a bank of all previous sub-layer outputs (up to 23 sources): `full_attnres_route`. Pure in-graph math. |
| GDN layer | `in_proj` → split qkv / z / a / b; depthwise causal conv (kernel 4) over qkv with a 3-row history; per-token delta-rule recurrence over a state `[4 heads, 128, 128]` **accumulated in fp32**; RMS-gated output. State per layer: conv history `[1536, 3]` + recurrent `[4,128,128]`. |
| Attention layer | 16 heads × 32, 4 KV heads, QK RMSNorm + per-head temperature, interleaved RoPE, sigmoid output gate. K/V per row per layer is tiny: `[4, 32]` each. |
| FFN | Layer 0 dense (SiLU-gated, hidden 2048). Layers 1–10 latent MoE: `latent_down` 1024→256, 64 experts each `gate_up` `[2·1536, 256]` + `down` `[256, 1536]`, `latent_up` 256→1024. Router: RMSNorm → linear 1024→64; top-2 of `logits − balancing_biases`; weights = softmax of the two selected raw logits. |
| Head | RMSNorm → linear → `[10, 4098]` logits → `15·tanh(x/15)`. |
| Size | `model.pth` 1.77 GB bf16 ≈ 886 M params; ≈ 755 M of them are expert weights. |
| Codec | ZAC-1, 15 Hz, 10 codebooks × 4096, hop 2940 → 44.1 kHz. Decoder head `keep2_plain` (518 MB fp32 checkpoint; causal transformer upsampling 15 → 240 Hz + causal multi-resolution iSTFT). Upstream runs decoder heads in fp32. Streaming decode re-decodes a few already-emitted frames as left context (`overlap_frames` default 4); see `zonos3/codec/stream_host.py`. |
| Delay | Codebook `j` is delayed `j` frames (`shear` / `shear_up`). After EOA (4096) is sampled, an 11-step countdown finishes the sheared tail. |
| Sampling | Per codebook multinomial: temperature 0.75, top-k 80, top-p 0.69, repetition window 96 / penalty 2.4 / first 6 codebooks; max 1024 frames (~68 s). See `sample_row` in `reference/synth.py`. |

Upstream's own on-device quantization (ggml/MLX default `backbone-ptq.gguf`, 0.66 GB):
**4-bit experts, 8-bit everything else ("mixers")**. Use that as the starting point.

## 3. Key design decisions

### 3.1 MoE: dense-masked first
Top-2 routing is data-dependent selection of expert weights. A gather/index_select on
the expert tensors by a runtime index is the exact pattern that has mis-lowered in
Core AI before. So:

- **Baseline (must work first):** compute all 64 experts and combine with a
  `[64]` weight vector that is zero except at the two chosen experts
  (`topk` → scatter/one-hot → masked softmax, or compare-against-kth-value to avoid
  scatter). Cost per row ≈ 64 × 3·1536·256 ≈ 75 M MACs per layer, ≈ 0.75 G MACs per
  step, ≈ 11 G MACs per second of audio — comfortably real-time on the GPU.
  Token-exact with the reference by construction.
- **Optimization (only if measurement says it's needed):** select the two experts'
  weights (one-hot matmul over the expert axis or a real gather) and verify it lowers
  correctly at full scale, not just in a micro-probe.

### 3.2 One step graph, plus block prefill without padding
- `step_zonos3` (the detection key): one row in → logits `[10, 4098]` out, with all
  state functional: inputs/outputs for the 9 GDN conv histories, 9 GDN recurrent
  states, and the new K/V row for the 2 attention layers. The host owns the state
  buffers and the attention K/V caches (`[maxSeq, 4, 32]` per layer, masked by
  position) and passes them back in. No in-graph state writes.
- `prefill_zonos3_<T>` for T ∈ {32, 8}: T rows per call with the GDN recurrence
  unrolled. The host decomposes a prompt of N rows greedily into 32s, 8s and single
  steps, so **no padding is ever needed** (padding rows would corrupt the recurrent
  state). Only the last row's logits matter.
- Speaker and condition rows: the host supplies embeddings, not ids. Export a small
  `embed_zonos3` only if needed; simpler is to have `step`/`prefill` take a
  pre-summed embedding row `[T, 1024]` and bundle the embedding tables
  (`multi_embedder`, `condition_embeddings`, and the stock voices **pre-projected**
  through `speaker_projection`) as raw fp16 arrays inside the asset for host lookup.
  That removes all gathers from the graphs.
- Fixed `maxSeq` for the attention caches (e.g. 1536 rows = prompt + 1024 frames +
  headroom); the engine caps text length accordingly and splits long text into
  sentences, each synthesized as its own generation.

### 3.3 Precision and compute placement
The GDN recurrent state is accumulated in fp32 upstream and carried for ~1000 steps;
fp16 drift is the top numerical risk. Try, in order, and keep the first that is
token-exact (greedy/argmax, fixed prompt) for ≥ 300 frames against the reference:
GPU with fp32 state math → GPU fp16 → ANE. Record what was measured. The codec
decoder likely needs fp32 or at least unquantized fp16; measure SNR against the
PyTorch decoder before quantizing it at all.

### 3.4 Codec decode
Export `decode_zac_<F>` for a few frame-count buckets (e.g. 8, 19, 34 including the
left-context overlap) taking codes `[F, 10]` (un-sheared) and returning PCM. Mirror
upstream's streaming schedule (chunks of 1, 2, 4, 8, 15, 15, … frames, 4 frames of
overlap re-decoded and discarded, silence-prefill frames decoded as context and never
emitted). Bundle the codebook embeddings in the graph. Source the decoder from
whichever is cleanest: `autoencoder/generator.pt` (8 GB, has encoder too) +
`heads/keep2_plain`, or the `Zyphra/ZAC-1` / `-hf` repos, or `zac-keep2.gguf` as a
numerical reference.

### 3.5 Swift API shape
- New model-agnostic core target **`VoixfulSynthesis`** (sibling of `VoixfulSpeech`,
  no model deps): `Synthesizing` protocol — `voices`, `supportedLocales`,
  `prewarm()`, and `synthesize(_ text:, voice:, locale:, options:)` returning an
  `AsyncThrowingStream` of PCM chunks (Sendable struct: `[Float]` samples +
  sample rate); cancellation by terminating the stream / `cancel()`.
- Engine `Sources/VoixfulEngine/Zonos3/` (actor; `SerialGate` for one generation at a
  time; host sampler with a seedable RNG; shear handling; streaming decode), façade
  target **`VoixfulZonos3`**.
- **Do not add a case to `ModelBackend`.** STT consumers switch over it
  exhaustively (a new case broke PrivoVoice in 0.3.0). Add a separate
  `SynthesisBackend` enum + detection keyed on `step_zonos3`, and a parallel
  synthesis registry in `VoixfulKit`. `ModelBackend.detect` on a TTS asset must throw
  a clear error instead of falling through to Parakeet — add a test.
- Registry: add TTS entries so that existing `ModelRegistry` consumers never see
  them as transcription models (separate `tts-models.json` + loader is the safe
  choice). `excludeFromDownloads: true`. No WER-style accuracy score.
- CLI: `voixful speak "<text>" --model <aimodel> [--voice NAME] [--language xx]
  [--rate …] [--seed N] [--output out.wav]` (plays on the default output when no
  `--output`), and `voixful voices --model <aimodel>`.

### 3.6 Asset layout
`zonos3-mini-<quant>.aimodel/` containing the graphs plus: `zonos3.json` (special ids,
shapes, maxSeq, prefill block sizes, decode buckets, sampling defaults, condition
edges, silence frame, language list), `tokenizer.json` (SuperBPE 8192),
`embeddings.bin` (host lookup tables), `voices/` (27 voices: name, language, gender,
pre-projected speaker row; keep the upstream voice names).

## 4. Milestones (each has a pass/fail check; stop and report if one can't pass)

1. **Reference harness.** Minimal download (`lm/zonos3_mini/*`, registries, voices,
   decoder weights). Run upstream's plain-PyTorch reference on CPU with a fixed seed
   for one English and one German sentence; save rows + wav. Round-trip the wavs
   through Voixful STT to confirm the harness itself is intelligible.
2. **Torch export wrappers** (`step`, `prefill_T`, `decode_F`) with functional state
   and dense MoE. Check: greedy rows identical to the reference for ≥ 300 frames;
   decoder output matches the reference decoder (SNR ≥ 40 dB).
3. **Core AI fp16/fp32 export, unquantized.** Same checks on-device via a small
   Swift or Python driver. Decide compute placement here (§3.3).
4. **Swift engine + `VoixfulSynthesis` + CLI.** Check: `voixful speak` writes a wav
   whose STT round-trip equals the input text (English + one other language), with a
   fixed seed reproducible run to run.
5. **Quantize.** Start at 4-bit experts / 8-bit or fp16 rest / decoder unquantized.
   Check: STT round-trip still exact on ≥ 5 sentences × 3 languages; mel distance to
   the unquantized output reported. Pick the smallest variant that passes.
6. **Streaming + measurements.** Time to first audio, real-time factor, peak memory,
   per-function latency, asset size.
7. **Registries, docs, tests.** README section, `convert/README.md` tree + license,
   `MODEL_CARD.md` note, `scripts/verify-backends.sh` (round-trip check), unit tests
   for the tokenizer wrap, shear/unshear, sampler determinism with a seed, prompt
   layout against a golden dump from the reference, TTS/STT detection separation.

## 5. Risks, in order

1. GDN fp32 recurrence on ANE/GPU fp16 (drift over long generations).
2. Dense MoE prefill memory (`[T, 64, 3072]` activations at T=32 are fine; don't
   export larger T without checking).
3. Codec decoder lowering (causal iSTFT head: complex ops / overlap-add) — if the
   iSTFT won't lower, export up to the spectral frames and do the iSTFT on the host
   with Accelerate.
4. Quantization hurting voice quality in ways STT round-trips can't detect. Nobody
   can listen during development: report clearly that audio quality is unverified by
   ear and leave sample wavs for the owner.
5. Disk: the Core AI compiled-model cache grows without bound; clean it as you go.
