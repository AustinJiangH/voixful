# convert/ — model conversion pipelines (one directory per model)

Python tooling that converts upstream ASR checkpoints into the Core AI
`.aimodel` assets the Swift runtime loads. Organized **model by model**, mirroring
the `Sources/` backend layout (`VoixfulNemotronStreaming`, `VoixfulParakeetTDT`,
`VoixfulCohereTranscribe`, `VoixfulGraniteNAR`, `VoixfulCanaryQwen`): each model's
conversion is self-contained — its own `pyproject.toml` (deps differ per model —
Nemotron needs NeMo), its own package, its own README.

```
convert/
├── README.md                 ← you are here (brand overview)
├── nemotron-streaming/       ← Nemotron Speech Streaming 0.6B (RNN-T, streaming)
│                               + Nemotron 3.5 ASR 0.6B (40 locales; same pipeline, --model-id)
│   ├── pyproject.toml · README.md
│   └── nemotron_convert/     ← convert.py / extract.py / export.py / models.py / …
├── parakeet-tdt/             ← Parakeet TDT 0.6B v2/v3 (TDT, full-context)
│   ├── pyproject.toml · README.md
│   └── parakeet_convert/     ← convert.py / extract.py / export.py / models.py
├── cohere-transcribe/        ← Cohere Transcribe 2B (attention encoder-decoder)
│   ├── pyproject.toml · README.md   ← gated model — authenticate first (see README)
│   └── cohere_convert/       ← convert.py / extract.py / export.py / models.py
├── granite-speech/           ← Granite Speech 4.1 2B NAR (CTC + single-pass LLM editor)
│   ├── pyproject.toml · README.md
│   └── granite_convert/      ← convert.py / extract.py / export.py / models.py
├── granite-turboctc/         ← Granite Speech 5.0 TurboCTC 470M (pure CTC, one graph per window)
│   ├── pyproject.toml · README.md
│   └── turboctc_convert/     ← convert.py / export.py / models.py / reference.py
├── canary-qwen/              ← Canary-Qwen 2.5B (SALM: Conformer + Qwen3-1.7B)
│   ├── pyproject.toml · README.md
│   └── canary_convert/       ← convert.py / extract.py / export.py / models.py / …
├── granite-speech-5/        ← Granite Speech 5.0 2B (SALM: conformer + Q-Former + Granite LLM)
│   ├── pyproject.toml · README.md
│   └── granite5_convert/     ← convert.py / export.py / models.py / pipeline.py / parity.py / reference.py
├── qwen3-asr/                ← Qwen3-ASR 0.6B/1.7B (SALM: audio encoder + Qwen3)
│   ├── pyproject.toml · README.md
│   └── qwen3_asr_convert/    ← convert.py (--model 0.6B|1.7B; shipped: --graph v4, int8)
├── cohere-transcribe-2/      ← Cohere Transcribe 2 Nano / 2.0 (AED: FastConformer + GQA decoder)
│   ├── pyproject.toml · README.md
│   └── cohere2_convert/      ← convert.py (--model nano|2.0; shipped: int8-b32 fast encoder) / parity.py / codeswitch.py
└── whisper/                  ← OpenAI Whisper (attention encoder-decoder)
    ├── pyproject.toml · README.md
    └── whisper_convert/      ← convert.py / extract.py / export.py / models.py
```

Each model is self-contained (own `pyproject.toml`, own package, own license note);
all expose `convert.py --quantize {none,int8,palette4,palette6}` (cohere-transcribe-2 also `palette8`).
The shipped `<id>-v2.aimodel` assets come from each converter's v2 path (`--graph v2|v3|v4` or
`convert_v2`) with int8 weights, one scale per 32 input channels (`int8-b32`); each model's README
has the exact command. Only the gated Cohere Transcribe (03-2026) is still a palette4 build.

## Adding a new model

Create a sibling directory `convert/<model>/` with its own `pyproject.toml` and a
`<model>_convert/` package exposing a `convert.py` that emits a `.aimodel`. The
Swift side adds a matching `Voixful<Model>` backend conforming to `Transcribing`.
Nothing here is shared across models, so a new model's heavy/odd deps never leak
into the others.

## Encoder compression — `--quantize` (how the 0.x assets were built)

`convert.py` can compress the encoder via `coreai_opt`. Requires the `presets`
API and **`pydantic<2.10`** (the `>=2.0` default pulls a 2.14 alpha that breaks
coreai_opt's config models).

- `int8` / `int8-mmap` — INT8 **linear** weight-only (`QuantizerConfig.presets.w8()`).
- `palette4` / `palette6` — 4/6-bit **k-means palettization** (`KMeansPalettizerConfig.presets.w4/.w6`).

**Measured on M5 Pro (5.5 s `sample.wav`, streaming), vs the FP16 baseline:**

| Mode | `.aimodel` size | Runtime RAM | Speed | Transcript |
|---|---|---|---|---|
| FP16 (default) | 2.3 GB | 4.63 GB | 0.62 s | ✅ |
| `int8` (linear) | 619 MB (3.7×) | 4.63 GB | 0.67 s | ✅ |
| **`palette4` (4-bit)** | **328 MB (7×)** | **0.66 GB (7×)** | **0.37 s (1.7×)** | ✅ |

**Key finding: the compression *type* is everything.**
- **Linear INT8** cuts disk only — runtime RAM is unchanged, because Core AI
  specializes the `.aimodel` to float weights at load (W8A16 dequantizes for the
  FP16 matmuls). Storage/bandwidth win, not a memory win.
- **Palettization** keeps weights low-bit *in memory* and decompresses them
  just-in-time per layer, so we get **7× less RAM and 1.7× faster**, not just
  smaller disk. This is the lever to use for a memory-constrained deployment.

That held on the beta toolchain and the 0.x graphs. The v2 graphs instead keep int8
weights with one scale per 32 input channels (`int8-b32`) and fp16 activations on the
GPU: they are faster than the palette builds and match upstream far more often (each
`<id>` entry's `notes` in `Sources/VoixfulEngine/Resources/models.json` has the numbers).

Caveat: this convert pipeline predates the out-of-repo `preprocess_audio` baking,
so these compressed models run only via the streaming `feed()` path — the batch
`transcribe()` path needs the baked preprocessor. The existing Swift runtime loads
+ runs the palettized `.aimodel` as-is (no separate code needed).

## License

- This **conversion code** → Apache License 2.0 (repo root `LICENSE` / `NOTICE`).
- The **`.aimodel` assets it produces** (and any quantized/palettized derivative)
  inherit the license of their upstream checkpoint — one per model. Retain the
  upstream attribution + license when redistributing; see each per-model README and
  `../MODEL_CARD.md`:
  - **Nemotron** (`nvidia/nemotron-speech-streaming-en-0.6b`) →
    [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
  - **Nemotron 3.5 ASR** (`nvidia/nemotron-3.5-asr-streaming-0.6b`) →
    [OpenMDW-1.1](https://openmdw.ai/license/1-1/) (commercial use permitted;
    retain attribution).
  - **Parakeet** (`nvidia/parakeet-tdt-0.6b-v3`) → **CC-BY-4.0** (attribution only).
  - **Cohere Transcribe** (`CohereLabs/cohere-transcribe-03-2026`) → its own upstream
    license (gated model — see `cohere-transcribe/README.md`).
  - **Granite Speech** (`ibm-granite/granite-speech-4.1-2b-nar`) → **Apache-2.0**
  - **Granite Speech TurboCTC** (`ibm-granite/granite-speech-5.0-470m-turboctc`) → **Apache-2.0**
    (upstream weights; retain attribution).
  - **Granite Speech 5.0** (`ibm-granite/granite-speech-5.0-2b`) → **Apache-2.0**
    (upstream weights; retain attribution).
  - **Canary-Qwen** (`nvidia/canary-qwen-2.5b`) → **CC-BY-4.0** (attribution only).
  - **Qwen3-ASR** (`Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B`) → **Apache-2.0**
    (upstream weights; retain attribution).
  - **Cohere Transcribe 2** (`CohereLabs/cohere-transcribe-2.0-nano`, `CohereLabs/cohere-transcribe-2.0`)
    → **Apache-2.0** (upstream weights; retain attribution). Not gated, unlike the 03-2026 model.
  - **Whisper** (`openai/whisper-*`) → **MIT** (upstream weights; retain attribution).
