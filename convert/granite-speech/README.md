# convert/granite-speech — Granite Speech 4.1 2B NAR → Core AI `.aimodel`

Converts **IBM Granite Speech 4.1 2B NAR** (`ibm-granite/granite-speech-4.1-2b-nar`)
into a Core AI `.aimodel`. This is Voixful's **non-autoregressive (NAR)** backend —
a CTC acoustic pass followed by a **single bidirectional LLM edit pass**, so there
is no decode loop at all (two dispatches per clip).

## Why this model

- **Best WER we ship** (4.95 Open ASR Leaderboard avg) while staying fast live,
  because the LLM refines the CTC hypothesis in one pass instead of decoding
  token-by-token.
- **Different runtime shape** from every other backend — no autoregressive greedy
  loop, no KV cache threading. Exercises the "acoustic model + LLM editor" pattern.
- Multilingual: **en, fr, de, es, pt**.

## `.aimodel` entrypoints

```
encode_<F>(audio window of F encoder frames, F*320 samples @ 16 kHz)
    -> (audio_embeds [1, F/5, 2048], ctc_ids [1, F/4] i32)

edit_<A>_<U>(one bidirectional LLM pass)
    -> text ids [1, U] i32          # A = F/5 (pairs with its window), U = text bucket
```

The asset bundles `granite.json` (blank id, min edit length, window/bucket table)
and `tokens.json` (id → base64 raw-byte table for host-side BPE detokenize) inside
the `.aimodel` dir, so the specialize cache keys on the final contents.
`VoixfulGraniteNAR`'s `GraniteTranscriber` reads both — the asset is self-contained.

## Setup

Standalone, like the other convert dirs. Granite Speech NAR ships
`trust_remote_code` modeling that needs **transformers v5** APIs, so **do not share
a venv** with `convert/cohere-transcribe` (which pins `<5`).

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .                      # pulls the pre-release coreai wheels
uv pip install --pre coreai-opt          # required for the --quantize path
uv pip install "pydantic>=2.6,<2.10"
```

## Convert

> This section is the original (0.x) palette build. The shipped asset is `granite-speech-4.1-2b-nar-v2.aimodel`; see [v2 graphs](#v2-graphs---graph-v2-granite_convertfastpy).

```sh
python -m granite_convert.convert --output granite-nar-palette4.aimodel \
    [--windows 200,400,800,1600] [--quantize none|palette4|palette6] \
    [--check-wav path.wav]
```

Weight sharing mirrors the other converters: the encoder/projector and the LLM are
palettized **once** (on the largest-window wrapper) and grafted into every other
window's wrapper, so the multi-window asset carries one copy of each weight set.
After palettization, a full-pipeline transcript self-check runs in pure torch
**before** the (slow) export and aborts on quality collapse.

## v2 graphs (`--graph v2`, `granite_convert/fast.py`)

```sh
python -m granite_convert.convert --graph v2 --quantize int8-b32 \
    --windows 200,400,600,800,1000,1200,1400,1600 \
    --output ~/repos/voixful-models/2026-12/granite-speech-4.1-2b-nar-v2.aimodel
```

Same two-function contract. fp16 activations and int8 weights (one scale per 32 input
channels) on every Linear of both functions (`out_mid`, 348 wide, stays fp16).
Encoder: q/kv fused, block attention as one composite SDPA over `[blocks, H, 200, D]` with
Shaw's q·rel term as the additive mask, 1x1 up/down convs as Linears, BatchNorm folded into
the depthwise conv, the 0.5 FFN factor folded into `down_proj`; the projector is upstream's.
Editor: composite `rms_norm` and SDPA (grouped-query inside; NOTE the composite takes a
BOOLEAN mask), fused q/k/v and gate/up, `residual_multiplier` folded into `o_proj` /
`down_proj`, RoPE cos/sin precomputed per function, lm_head on the text segment only.
Each window gets edit functions for text buckets 64 / 128 / its maximum (`text_buckets` in
`granite.json`; the engine picks the smallest that holds the slotted hypothesis; older
assets list one bucket and keep working).

Measured (M5 Pro, idle GPU, warm median of 10 after 2, FLEURS en_us rows 110 / 300 = 10.0 /
25.7 s; mlx-audio 0.6.10 in the same session):

| asset | 10.0 s | 25.7 s | parity | size | peak footprint | cold load |
|---|---|---|---|---|---|---|
| palette4 (0.x) | 358.5 ms | 633.9 ms | 8/31 | 1131 MB | 8.83 GB | 10.9 s |
| v2 int8-b32, one bucket per window | 70.7 | 152.9 | | 2881 MB | 1.38 GB | 26 s |
| v2 int8-b32, buckets 64 / 128 / max | **68.5** | **133.3** | 26/31 | 2888 MB | 2.56 GB | 33 s |
| MLX bf16 / 5-bit | 72.4 / 70.6 | 151.3 / 150.3 | | | | |

Split (10.0 / 25.7 s): encode 37 / 77 ms, edit 32 / 58 ms. Parity = text-identical to the
upstream fp32 `transcribe` on 23 English + 8 de/fr/es/pt FLEURS clips; v2 misses: `pro` ->
`proct`, `tognet` -> `toget`, `kowlloon` -> `kowloon`, `bieber` -> `biber`, one comma.
Converting needs ~15 min of CPU (to_coreai + save 360 s for 28 functions).

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from `ibm-granite/granite-speech-4.1-2b-nar`
  (**Apache-2.0** upstream); retain the upstream license + attribution when
  redistributing.
