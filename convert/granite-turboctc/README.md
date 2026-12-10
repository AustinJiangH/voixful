# Granite Speech 5.0 TurboCTC → Core AI

Converts [`ibm-granite/granite-speech-5.0-470m-turboctc`](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
(470M, English, Apache-2.0) into a self-contained `.aimodel` for the
`VoixfulGraniteTurboCTC` backend.

The model is a 16-layer block-attention conformer with self-conditioned CTC and
a 16,384-entry byte-level BPE head, decoded greedily — so the asset is **one
graph per audio window and nothing else**:

| Function | Inputs | Output |
|---|---|---|
| `ctc_<F>` | `audio [1, F*320] f32`, `length [1] i32` (real samples) | `ids [1, F/4] i32` (per-frame argmax, blank 0 past `length`) |

Everything model-side is in-graph: the exact `GraniteSpeech5FeatureExtractor`
front-end (STFT/mel via DFT matmuls, log10 floor at max−8, deltas, 2-frame
stacking), the encoder's padding mask (driven by `length`, so a padded window
decodes exactly like the unpadded clip), the CTC head and the argmax. The
Swift side only collapses repeats/blanks and detokenizes with the bundled
`tokens.json`. `turboctc.json` carries the window table.

Default windows: 256 / 512 / 1024 / 1536 stacked 50 Hz frames (≈5 / 10 / 20 / 30 s).

Output is **lowercase without punctuation** (plain CTC); numbers come out
normalized ("12%", "1st").

## Setup

Own venv — the checkpoint uses native `GraniteSpeech5ForCTC` weight names, so
it needs `transformers>=5.16` (do not share with `convert/granite-speech`):

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --pre -e . coreai-opt
```

## Convert

> This section is the original (0.x) palette build. The shipped asset is `granite-speech-5.0-470m-turboctc-v2.aimodel`; see [v2 graph](#v2-graph---graph-v2-turboctc_convertfastpy).

```sh
# coreai-opt JIT-compiles its k-means kernel with ninja: keep the venv on PATH
PATH=$PWD/.venv/bin:$PATH python -m turboctc_convert.convert \
    --quantize palette4 --check-wav ../../fixtures/sample.wav \
    --output granite-speech-5.0-470m-turboctc-palette4.aimodel
```

`--check-wav` runs the palettized torch pipeline and prints it next to the
fp32 upstream reference before the (slower) export.

## v2 graph (`--graph v2`, `turboctc_convert/fast.py`)

```sh
python -m turboctc_convert.convert --graph v2 --quantize int8-b32 --windows 256,512,1024,1536 \
    --output ~/repos/voixful-models/2026-12/granite-speech-5.0-470m-turboctc-v2.aimodel
```

Same `ctc_<F>` contract and fp32 in-graph front-end; the conformer is rebuilt for the GPU:
fp16 activations (the mid-layer CTC softmax in fp32), q/k/v fused, block attention as ONE
composite SDPA over `[blocks, H, 128, D]` with Shaw's relative-position term (q . rel) plus
the key padding mask as the additive mask, padding masks computed once per rate,
BatchNorm folded into the depthwise conv, the 0.5 FFN factor folded into `linear2`, int8
weights with one scale per 32 input channels on every Linear (shared by all windows).

The upstream checkpoint was re-released on 2026-10-21 (after the palette4 asset): it now
emits cased, punctuated text and ships a SentencePiece (byte-fallback) vocabulary.
`_dump_token_table` flattens either vocabulary to the raw-byte `tokens.json` the Swift side
reads (`▁` -> space, `<0xHH>` -> one byte, added special tokens -> empty).

Measured (M5 Pro, GPU idle, warm median of 10 after 2, FLEURS en_us rows 110 / 300 = 10.0 /
25.7 s; mlx-audio 0.6.10 bf16 in the same session):

| asset | 10.0 s | 25.7 s | parity (23 clips) | size | peak footprint | cold load |
|---|---|---|---|---|---|---|
| palette4 (0.x, old checkpoint) | 33.4 ms | 78.2 ms | 0/23 (other revision) | 272 MB | 1.02 GB | 4.3 s |
| v2 int8-b32 | **10.1 ms** | **21.5 ms** | 21/23 | 566 MB | 0.35 GB | 6.3 s |
| MLX bf16 | 14.0 ms | 23.7 ms | | | | |

Parity is text-identical to the upstream fp32 `generate` on unpadded audio. The two
misses: `M--16` -> `M--1teen`, `Reentry` -> `Re-entry`. With six windows (5.12 s steps)
the speed is the same (10.2 / 21.3 ms) but the cold load is 10.8 s, so the asset keeps the
four windows. CPU time per pass is 8–11 ms: at this size the pass is close to CPU-encode
bound (~1,700 ops per window).

## License

Upstream weights: Apache-2.0 (IBM). Converter code: Apache-2.0.
