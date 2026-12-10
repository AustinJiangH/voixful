# convert/parakeet — Parakeet TDT 0.6B → Core AI `.aimodel`

Converts NVIDIA **Parakeet TDT 0.6B** (`nvidia/parakeet-tdt-0.6b-v3` / `-v2`) into a
Core AI `.aimodel` — a full-context, TDT-transducer backend for Voixful.

## How it differs from the Nemotron pipeline

| | Nemotron streaming | Parakeet TDT |
|---|---|---|
| Encoder | cache-aware FastConformer (streaming, 3 cache tensors) | **full-context** Conformer (offline/batch, **no caches**) |
| Decoder/joint | standard RNN-T | **TDT** (Token-and-Duration Transducer) |
| Joint output | `[B,T,U, vocab+1]` | `[B,T,U, vocab+1 + num_durations]` (8193 + 5) |
| Vocab | 1024 | 8192 |
| License | NVIDIA Open Model License | **CC-BY-4.0** |

Two consequences for the runtime (see below):
1. The encoder takes the **whole clip's** mel at once (fixed at 1000 frames here —
   `coreai_torch 0.4.0` can't carry a dynamic time axis), not streamed chunks.
2. Greedy decode must **split the joint output** into token + duration logits and
   **advance the encoder time index by the predicted duration** — a TDT decoder,
   not the RNN-T `GreedyRNNTDecoder`.

## Setup

Standalone, like the other convert dirs — `uv` + Python 3.12 + the pre-release
Apple `coreai` wheels:

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .                      # pulls the pre-release coreai wheels
uv pip install "pydantic>=2.6,<2.10"     # required for the --quantize path
```

(Plain pip works too with `--pre`: `python3.12 -m venv .venv && pip install --pre -e .`.)

## Run

> This section is the original (0.x) palette build. The shipped asset is `<id>-v2.aimodel`; see [v2 assets](#v2-assets-id-v2aimodel).

```sh
python -m parakeet_convert.convert --quantize palette4 --output parakeet-tdt-0.6b-v3-palette4.aimodel
# --quantize: none | int8 | palette4 | palette6
```

## v2 assets (`<id>-v2.aimodel`)

```sh
python -m parakeet_convert.convert --model-id nvidia/parakeet-tdt-0.6b-v2 \
    --quantize int8-b32 --fast-graph --dtype float16 \
    --output ~/repos/voixful-models/2026-12/parakeet-tdt-0.6b-v2-v2.aimodel
python -m parakeet_convert.dump_transducer --model-id nvidia/parakeet-tdt-0.6b-v2 \
    --asset ~/repos/voixful-models/2026-12/parakeet-tdt-0.6b-v2-v2.aimodel --inside
```

(same for `-v3`). Toolchain: coreai-torch 0.4.4, coreai-core 1.0.0, coreai-opt 0.5.0,
torch 2.13, numpy < 2.5 (NeMo's numba).

- **Encoder graph** (`--fast-graph`, `models.use_fast_graph`): self-attention is one fused
  q/k/v Linear and `F.scaled_dot_product_attention` (Core AI's composite SDPA) with the
  Transformer-XL position term passed as the additive mask (parakeet-mlx's trick); the
  position projections `linear_pos(pos_emb)` are precomputed once for the largest window
  and sliced per window; the conv module's pointwise convs are Linears and its
  BatchNorm is folded into the depthwise conv.
- **Precision**: fp16 activations, int8 weights with one scale per 32 input channels on
  every Linear (`--quantize int8-b32`); convs stay fp16.
- **Decode**: the TDT prediction/joint loop on the CPU (Accelerate) from
  `transducer.json/.bin` inside the asset. The 0.x HF assets never carried the sidecar,
  so installed apps ran one GPU `join_fused` dispatch per step (48/85 ms of decode on the
  10.0/25.7 s clips; CPU: 13/22 ms on v2, 34 ms on v3 at 25.7 s).

What did not work (measured):
- **fp32 activations with int8 weights**: the int8 dequant is folded to dense fp32 per
  function at specialization — 2 windows made a 4.6 GB compiled cache; 9 windows peaked at
  57 GB RSS (free memory 41 GB → 0.5 GB) on the first load.
- **NeMo's attention with plain (int8/fp16) weights**: computing `linear_pos(pos_emb)` in
  the graph cost ~0.35 GB of transient specialization memory per layer per window (8
  layers × 1 window: 7.6 GB RSS). Precomputed: the whole 9-window asset loads cold in
  16 s at 3.0 GB RSS (palette4 0.x asset: 12.5 s, 1.3 GB).
- **int8 Conv1d** fails to specialize on the GPU (`'mps.permute' op inferred type(s) …
  incompatible`), hence the pointwise-convs-as-Linears rewrite.

Measured (M5 Pro, GPU, warm median of 10 after 2, engine kept loaded; FLEURS en_us rows
110 / 300 = 10.0 / 25.7 s):

| | 0.x palette4 (HF) | v2 | parakeet-mlx 0.8.0 bf16 |
|---|---|---|---|
| v2: 10.0 s / 25.7 s | 102.8 / 185.8 ms | **33.6 / 54.4 ms** | 84.9 / 155.7 ms |
| v3: 10.0 s / 25.7 s | 101.6 / 184.1 ms | **41.0 / 68.4 ms** | 89.0 / 168.4 ms |

Accuracy vs NeMo fp32 greedy (same text): v2 21/23 English clips (0.x: 9/23); v3 32/39
clips in 9 languages (0.x: 11/39). Size 786 / 845 MB (0.x 342 / 377 MB); peak footprint
~0.76 / 0.79 GB (0.x 1.21 / 1.23 GB).

## Status / results

> This section describes the original (0.x) palette build; the v2 numbers are in [v2 assets](#v2-assets-id-v2aimodel).

**Conversion + Swift runtime both work.** The converter produces a 3-function
`.aimodel` (`encode`/`predict_step`/`join`), and `VoixfulEngine`'s
`ParakeetTDTEngine` runs it end-to-end (full-context encode + TDT greedy decode).
Drive it with:

```sh
voixful transcribe clip.wav --model parakeet-tdt-0.6b-v3-palette4.aimodel
```

Both the FP16 and `palette4` variants produce NeMo-identical transcripts; palettizing
the encoder cuts the asset from 2.3 GB to ~364 MB with no quality loss (same lever as
the Nemotron pipeline).

### Runtime gotchas (what the TDT path needs that the RNN-T path doesn't)

The `ParakeetTDTEngine` is a separate backend from the streaming Nemotron engine
because four things differ from the streaming path — each was a real bug found
bringing it up:

1. **`normalize: per_feature`.** Parakeet's preprocessor standardizes each mel bin
   to zero-mean/unit-std over the utterance (Nemotron uses `normalize: NA`). Feed
   un-normalized mel and the encoder goes out-of-distribution → the TDT decoder
   collapses to the prediction network's language-model prior (fluent nonsense).
2. **`torch.stft(center=True)` window centering.** With `win_length(400) < n_fft(512)`
   the Hann window sits **centered** in the FFT frame. Left-aligning it shifts every
   frame `(512-400)/2 = 56` samples early — enough to wreck the acoustics. The Swift
   `MelExtractor` now takes a `frameStartOffset` (Parakeet passes 56; Nemotron 0).
3. **SOS seed.** NeMo seeds the predictor with `g₀ = LSTM(zero_embed, zero_state)`,
   *not* a literal zero vector. The prediction embedding uses `padding_idx = blank`,
   so feeding the blank token once before decoding reproduces `g₀` exactly. Without
   it the joint emits blank through the start of the clip (lost first sentence).
4. **TDT greedy decode.** Split the joint output into token logits `[0, 8193)` and
   duration logits `[8193, 8198)`; argmax both; advance the encoder time index by the
   predicted duration (0–4), not always +1, with a per-frame symbol cap of 10.

## License

- Conversion code → Apache-2.0 (repo root `LICENSE`/`NOTICE`).
- `.aimodel` weights → derived from `nvidia/parakeet-tdt-0.6b-v3`, **CC-BY-4.0**
  (attribution only). Credit NVIDIA / the source model when redistributing.
