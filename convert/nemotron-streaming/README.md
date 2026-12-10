# convert/ — NeMo -> torch.export -> coreai_torch

Python pipeline that turns `nvidia/nemotron-speech-streaming-en-0.6b` into a single
multi-function `.aimodel` containing three named inference functions: `encode`,
`predict_step`, and `join`. The `VERIFY` comments throughout this package track the
remaining open questions.

## Install

**Recommended (verified 2026-06-11):** use `uv` + Python 3.12. `uv` handles the
pre-release pin (`coreai-torch` depends on `coreai-core==1.0.0b1`, which plain
`pip install` skips by default).

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .
uv pip install "pydantic>=2.6,<2.10"   # required for the --quantize path; see ../README.md
```

**Alternative (pip):** plain pip works with `--pre`:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install --pre -e .
```

NeMo 26.06 and `coreai-torch` (**≥ 0.4.1** — 0.4.0 exports fail to load from
macOS 27 beta 3 on) both run cleanly on the same PyTorch 2.11.0 / Python 3.12
install — no two-env workaround required. Python 3.13/3.14 wheels for several
NeMo deps are spotty as of 2026-06; stick to 3.12.

## Auth

The Nemotron checkpoint may be gated. If `nemo_asr.models.ASRModel.from_pretrained`
fails to download weights, log in to Hugging Face first:

```sh
huggingface-cli login
```

## Run

> This section is the original (0.x) palette build. The shipped asset is `<id>-v2.aimodel` (built with `convert_v2`); see [v2 assets](#v2-assets-convert_v2--shipped-as-id-v2aimodel).

```sh
python -m nemotron_convert.convert --output ./nemotron-streaming.aimodel
```

Optional flags:

- `--model-id` (default `nvidia/nemotron-speech-streaming-en-0.6b`)
- `--max-chunk-frames` (default `112`, i.e., 1120 ms at a 10 ms hop)

Output: a single FP16 `.aimodel` at `--output`. Add `--quantize palette4` for the
4-bit palettized model (7× smaller disk + RAM, faster) — see `../README.md`.

## Nemotron 3.5 ASR (multilingual, 40 locales)

The same pipeline converts `nvidia/nemotron-3.5-asr-streaming-0.6b` (the commands below build the
0.x palette asset; the shipped one comes from `convert_v2`, see [v2 assets](#v2-assets-convert_v2--shipped-as-id-v2aimodel))
(`EncDecRNNTBPEModelWithPrompt`; needs **nemo-toolkit ≥ 3.0.0**, i.e. NeMo 26.06 —
install it unpinned, it needs pydantic ≥ 2.10, which coreai-opt ≥ 0.5 accepts):

```sh
PATH=$PWD/.venv/bin:$PATH \
python -m nemotron_convert.convert --model-id nvidia/nemotron-3.5-asr-streaming-0.6b \
    --quantize palette4 --palette-scope ff \
    --output nemotron-3.5-asr-streaming-0.6b-palette4.aimodel
python -m nemotron_convert.dump_transducer --model-id nvidia/nemotron-3.5-asr-streaming-0.6b \
    --asset nemotron-3.5-asr-streaming-0.6b-palette4.aimodel
```

Differences handled automatically (keyed on the model having a `prompt_kernel`):

- **Language prompt** — NeMo concatenates a 128-dim one-hot (broadcast over time)
  to the encoder output and projects it back to 1024 with `prompt_kernel` before
  the joint. That fusion is baked into every `encode*` function, which gains a
  `lang_id` `[128]` float input. Slot indices come from the checkpoint's
  `model_defaults.prompt_dictionary` (en-US 0, de-DE 9, … `auto` 101).
- **Left context 56** (not 70): `cache_last_channel` is `[1,24,56,1024]`; the
  1120 ms tier is `[56,13]` (the checkpoint's *default* is `[56,3]`, so the
  converter pins the tier per window explicitly).
- **Vocab 13087 + blank** (language tags such as `<de-DE>` are pieces; the
  runtime strips them).
- **Quantization: use `--palette-scope ff`.** Whole-encoder palette4 (fine for
  the English model) wrecks the multilingual output on-device: Spanish became
  garbage or Cyrillic in auto mode, Japanese came out empty, while FP16 is
  correct. Keeping the prompt MLP FP16 alone doesn't fix it. palette6 converts
  but trips an MPSGraph conv-lowering assert at load. `ff` palettizes only the
  conformer feed-forward Linears (attention, conv, subsampling and prompt MLP
  stay FP16): 1.1 GB on disk (FP16 is 2.45 GB), ~0.57 GB peak footprint,
  en/es/de match FP16 within a word, ja partly degraded.
  Measured on M5 Pro with `say`-synthesized clips. The palettizer's C++ k-means
  extension needs `ninja` on `PATH`, hence the `PATH=` prefix.
- A `nemotron.json` sidecar inside the asset carries the blank id, cache shapes
  and prompt dictionary; the Swift runtime uses it to tell the asset apart from
  the English one (absent ⇒ English defaults).

## v2 assets (`convert_v2`) — shipped as `<id>-v2.aimodel`

```sh
PATH=$PWD/.venv/bin:$PATH   # NeMo 3.0 + coreai-torch 0.4.4 + coreai-opt 0.5.0 (uv venv, Python 3.12)
python -m nemotron_convert.convert_v2 --model-id nvidia/nemotron-speech-streaming-en-0.6b \
    --weights int8-b32 --skip-quant self_attn --output nemotron-speech-streaming-en-0.6b-v2.aimodel
python -m nemotron_convert.convert_v2 --model-id nvidia/nemotron-3.5-asr-streaming-0.6b \
    --weights int8-b32 --skip-quant self_attn --output nemotron-3.5-asr-streaming-0.6b-v2.aimodel
```
~90 s each, ~9 GB peak RSS.

**Why (the dropped-words bug, 2026-12-10).** On 23 FLEURS `en_us` clips the published assets made
349/572 (English) and 133/572 (3.5) word errors through the `voixful` CLI, with whole phrases
missing ("Congress began. The obscenity. It specified that the FBI must. Pornography."), while the
synthetic `fixtures/sample.wav` was nearly right. Two causes, found by comparing the asset and the
engine's feeding stage by stage against NeMo fp32 on that clip:
1. **Chunk contract.** NeMo's cache-aware encoder expects every chunk after the first to start
   with the last 9 mel frames of the previous one (`streaming_cfg.pre_encode_cache_size`) and drops
   the 2 subsampled frames they produce (`drop_extra_pre_encoded`). The engine fed
   non-overlapping 128 / 72 / 32-frame chunks, so each call returned 14 / 7 / 2 frames
   (112 / 56 / 16 mel frames' worth) and 16 mel frames of new audio per chunk were never encoded.
   (`encode_256` had a patched `valid_out_len` but the same gap.)
2. **Weights.** Whole-encoder palette4 moved the English encoder output by 78–95 % (relative L2 vs
   NeMo fp32, per 128-frame chunk, from the first chunk on); the 3.5 asset's FF-only palette4 by
   24–65 %. The same graph exported without compression matches NeMo to 8e-6.
   In fp32 with the old feeding the text was nearly right; the palette weights did most of the damage.

**What v2 does** (`fast.py`, engine `Sources/VoixfulEngine/Nemotron/NemotronV2.swift`):
- `encode_<9+8(r+1)k>`: 9 pre-encode frames + k sub-chunks of the tier [left, r]; one call equals
  k streaming steps (max |diff| 1e-5 in fp32). k = 1 per trained tier (English r = 0/1/6/13,
  3.5 r = 0/3/6/13) for live streaming; k = 4/12/24 at r = 13 for batch, so a 25.7 s clip is the
  first chunk plus one dispatch.
- `encode_first_<8(r+1)-7>`: an utterance's first chunk the way NeMo's own streaming buffer does it
  (no pre-encode cache, nothing dropped). Starting with 9 zero frames + drop instead loses
  utterance-initial words ("The quick brown fox" -> "Quick brown fox").
- Encoder graph: fused q/k/v over [cache | chunk], composite SDPA with the rel-shifted position
  term + chunked-limited mask as the additive mask, `linear_pos` precomputed once and sliced,
  pointwise convs as Linears, causal depthwise conv fed [cache | chunk], fp16 activations, caches
  fp32 at the boundary.
- Weights: int8, one scale per 32 input channels, on the feed-forward and conv Linears; attention
  Linears fp16 (`--skip-quant self_attn`). All-int8 English: 63 word errors (one "and" -> "in");
  all-fp16 weights: 62 but 41 GB RSS while specializing 11 functions and a 3.3 s cached load
  (fp16 constants are replicated per function); fp16 attention only: 62, 8.9 GB fresh / 5.8 GB
  cached RSS, 1.1 s cached load, same speed as all-int8.
- Sidecars inside the asset: `nemotron.json` (window table; its presence switches the engine to
  the v2 path), `mel.json/.bin` (NeMo's STFT window and filterbank: the engine computes NeMo's
  log-mel exactly, constant centre padding, for live and batch), `transducer.json/.bin` (CPU RNN-T;
  the joint runs per block of 16 frames over blank runs).

Measured (M5 Pro, GPU; "Device Utilization %" 63–88 % from other apps during the batches; Voixful
and mlx-audio 0.6.10 alternated A B A B, two rounds; warm median of 10 after 2):

| | v2 English | mlx-audio English | v2 3.5 | mlx-audio 3.5 (bf16) | palette English / 3.5 |
|---|---|---|---|---|---|
| batch 10.0 / 25.7 s | **47 / 69 ms** | 222–224 / 552–555 | **91–94 / 128–136** | 472–476 / 1171–1184 | — |
| live chunk (160 / 1120 ms tier) | 7 / 12 ms | | 11 (320 ms) | | 19 / 31–34 ms |
| word errors, 23 FLEURS en clips | **62/572** | 62 | **80/572** | 81 | 349 / 133 (1 and 2 empty clips) |
| upstream NeMo fp32 (same feeding) | 62 | | 80 | | |
| size | 858 MB | | 975 MB | | 336 / 1194 MB |
| peak footprint | 0.70 GB | | 0.80 GB | | 0.69 / 0.61 GB |
| load fresh / cached | 15.0 / 1.1 s | | 15.5 / 1.2 s | | 5.0 / 0.3 s; 23.6 / 0.9 s |

mlx-audio times `model.generate(path)` (file read + mel + streaming encode + decode); Voixful times
`transcribe(audio:)` from 16 kHz samples, so the procedures differ by the file read. The live
(1120 ms tier) and batch transcripts are identical on all 23 clips; the 3.5 asset matches
mlx-audio's text on de/es/ja/fr spot checks.

## License

- **Nemotron 3.5 ASR** `.aimodel` weights → [OpenMDW-1.1](https://openmdw.ai/license/1-1/).

- This **conversion code** → Apache License 2.0 (repo root `LICENSE` / `NOTICE`).
- The **`.aimodel` weights** → derived from `nvidia/nemotron-speech-streaming-en-0.6b`,
  governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  See `../../MODEL_CARD.md`.

## Verify parity

```sh
python -m nemotron_convert.verify_parity \
    --aimodel ./nemotron-streaming.aimodel \
    --wav ./fixtures/sample.wav
```

Checks: encoder SNR >= 40 dB vs. the NeMo reference and exact token-sequence match
on the same 30-second clip.
