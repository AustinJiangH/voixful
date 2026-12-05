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

```sh
python -m nemotron_convert.convert --output ./nemotron-streaming.aimodel
```

Optional flags:

- `--model-id` (default `nvidia/nemotron-speech-streaming-en-0.6b`)
- `--max-chunk-frames` (default `112`, i.e., 1120 ms at a 10 ms hop)

Output: a single FP16 `.aimodel` at `--output`. Add `--quantize palette4` for the
4-bit palettized model (7× smaller disk + RAM, faster) — see `../README.md`.

## Nemotron 3.5 ASR (multilingual, 40 locales)

The same pipeline converts `nvidia/nemotron-3.5-asr-streaming-0.6b`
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
