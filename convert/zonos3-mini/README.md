# convert/zonos3-mini — ZONOS3-Mini TTS → Core AI `.aimodel`

The first **text-to-speech** model in Voixful: Zyphra's
[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) (weights Apache-2.0,
[code](https://github.com/Zyphra/ZONOS3-Mini) MIT) with the
[ZAC-1](https://huggingface.co/Zyphra/ZAC-1) `keep2_plain` decoder. Text in,
44.1 kHz speech out, streamed, 27 stock voices, ~40 languages.

## What gets exported

| Function | What it does |
|---|---|
| `step_zonos3` (detection key) | one prompt/generated row → logits `[10, 4098]` (softcapped) + new state |
| `prefill_zonos3_32`, `prefill_zonos3_8` | 32 / 8 rows with the GDN recurrence unrolled; the host splits a prompt greedily 32 → 8 → single steps, so nothing is ever padded |
| `decode_zac_{15,8,4,2,1}` | n undelayed code frames → the iSTFT head's two branch outputs (`[16n, 738]`, `[16n, 2210]`) + new codec state |

The LM is an 11-layer mix of 9 Gated-DeltaNet and 2 global-attention layers with
Full AttnRes (every sub-layer reads a softmax mix of all previous outputs) and a
64-expert latent MoE in layers 1–10. Design, all derived from upstream's
plain-PyTorch oracle (`zonos3/reference/lm.py`):

- **All state functional, host-owned.** Inputs/outputs: 9 GDN conv histories
  `[1536, 3]`, 9 recurrent states `[4, 128, 128]` (fp32), the new K/V rows of the
  2 attention layers; the host keeps the K/V caches `[1536, 4, 32]` (masked by
  position) and passes them in. No in-graph state writes.
- **No gathers.** The 11-table embedding sum, the speaker row
  (`speaker_projection` of the stock voice, pre-computed) and the condition rows are
  host lookups (bf16 tables bundled, exact copies of the checkpoint); RoPE cos/sin
  rows and the cache mask come from the host; codec codebook lookups are one-hot
  matmuls.
- **Dense-masked MoE.** All 64 experts run; a `[64]` weight vector that is zero
  except at the top-2 (`logits − balancing_biases`, compare-against-2nd-max)
  combines them. Token-exact by construction; fast enough (below), so the
  gathered-expert optimization was not needed.
- **GDN recurrence in fp32** even in the fp16 graph (and RMS statistics in fp32).
- **Codec chunk graph = upstream's stateful stream** (`ISTFTStream`): conv
  histories + K/V windows of the 10 kept transformer layers as functional state.
  The windows hold *un-rotated* K/V and every call rotates by positions relative to
  the chunk start (RoPE scores only depend on relative position), so no absolute
  position enters the graph. The overlap-add iSTFT + FIR mixer + 44160→44100 Hz
  resampler run on the host (Swift port of upstream's `codec/stream_host.py`, the
  same split as the ggml/web servers): the n_fft 736/2208 inverse FFTs are one
  sgemm against a real-IDFT basis.

Sidecars inside the asset: `zonos3.json` (geometry, ids, state shapes, sampling
defaults, conditions, silence frame, codec stream geometry, voices, languages),
`tokenizer.json` (SuperBPE-8192, sha256-pinned), `embeddings.bin` (bf16 tables),
`voices.bin` (27 pre-projected speaker rows), `codec.bin` (mixer + resampler kernel).

## Setup

```sh
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -e .
uv pip install --pre "coreai-opt>=0.2.1" "pydantic>=2.6,<2.10" "torchao==0.15.0"  # torchao 0.18 needs torch>=2.11
export TORCH_EXTENSIONS_DIR=$PWD/.venv/torch_extensions
git clone --depth 1 https://github.com/Zyphra/ZONOS3-Mini ~/src/ZONOS3-Mini && export ZONOS3_SRC=~/src/ZONOS3-Mini
export ZONOS3_HF=~/repos/voixful-models/2026-12/tts/hf   # lean download (≈2.9 GB, not the 30.9 GB repo):
hf download Zyphra/ZONOS3-Mini lm/zonos3_mini/model.pth lm/zonos3_mini/params.json \
   lm/zonos3_mini/tokenizer/superbpe8192.json --local-dir $ZONOS3_HF/ZONOS3-Mini
hf download Zyphra/ZONOS3-Mini --include 'registries/*' 'gguf/voices/*' --local-dir $ZONOS3_HF/ZONOS3-Mini
hf download Zyphra/ZAC-1 zac-1-decoder-keep2_plain.safetensors --local-dir $ZONOS3_HF/ZAC-1
```

The decoder comes from ZAC-1's `zac-1-decoder-keep2_plain.safetensors` (576 MB: the
exact `ISTFTCodec` state dict built from `generator.pt` + `heads/keep2_plain`, with
both configs in its metadata) instead of the 8 GB `autoencoder/generator.pt`.

## Run

```sh
python -m zonos3_convert.reference --text "Hello there." --voice Wyatt --seed 1 --out ref/en   # upstream oracle (CPU)
python -m zonos3_convert.reference --greedy --text "<long paragraph>" --out ref/greedy
python -m zonos3_convert.parity lm --ref ref/greedy        # torch wrappers vs the oracle (greedy rows)
python -m zonos3_convert.parity codec --ref ref/en         # torch codec chunks vs the whole decode
python -m zonos3_convert.convert --lm-dtype fp16 --experts palette6 --rest palette8 \
    --output ~/repos/voixful-models/2026-12/tts/zonos3-mini-e6m8-fp16.aimodel        # the shipped variant
python -m zonos3_convert.compare rows --ref ref/greedy --dump <ZONOS3_DUMP_DIR>    # on-device checks (Swift dumps)
python -m zonos3_convert.roundtrip --asset X.aimodel --stt qwen3-asr-0.6b-palette4.aimodel --out rt/X
python -m zonos3_convert.goldens --out ../../fixtures/zonos3_goldens.json        # Swift unit-test goldens
```

`convert.py` refuses to overwrite an existing path. **On-device numbers come from
the Swift engine**: the `coreai.runtime` Python bindings in this toolchain run a
slow CPU reference path and ignore the compute-unit preference (a 64M-param matvec
takes 40 ms in Python and 2 ms through the system framework). The engine's
`ZONOS3_DUMP_DIR` (prompt, rows, per-step argmax, raw PCM), `ZONOS3_FORCE_ROWS`
(teacher-force rows into the decoder), `ZONOS3_STREAM_CODEBOOKS` and
`ZONOS3_TRACE=1` hooks feed `compare.py`.

## Measured (M5 Pro, macOS 27)

**Exactness (fp32 asset, unquantized).** Torch wrappers: 422/422 greedy rows
identical to the oracle (EOS frame 411 = 411), teacher-forced logits max |Δ| 4.3e-5,
codec stream vs whole decode SNR 108.6 dB. **On device (GPU):** prompt rows
identical, **422/422 greedy rows identical**, decoder SNR **106.7 dB** (whole
frames; upstream's default early partial decode of the first frame gives 30.6 dB
overall by design — the first frame is decoded from its semantic code alone). ANE
also gave 422/422 but runs slower; **CPU placement is broken** (all-zero rows) and
is not used.

**Placement:** LM and codec on the GPU (defaults; `VOIXFUL_COMPUTE` /
`VOIXFUL_COMPUTE_CODEC` override).

**Quantization** (round trip: 5 sentences × en/de/es through Qwen3-ASR 0.6B, seeds
11–15, normalized-text exact match; log-mel distance is DTW-aligned mean |Δ| dB vs
the fp32 take with the same seed):

| Variant | Disk | Round trip | log-mel vs fp32 | Warm RTF |
|---|---|---|---|---|
| fp32 graph, unquantized | 4028 MB | 15/15 | — | 0.37 |
| fp32, 4-bit experts + 8-bit mixers | 1319 MB | **13/15** (one 23 s runaway take, one word) | 7.07 dB | — |
| fp32, 6-bit experts + 8-bit mixers | 1543 MB | 15/15 | 6.25 dB | 0.29 |
| **fp16, 6-bit experts + 8-bit mixers (shipped)** | **1358 MB** | **15/15** | 6.37 dB | **0.19–0.22** |
| (fp32, a different seed: natural take-to-take spread) | | 15/15 | 6.62 dB | |

The mel distance is within seed-to-seed spread for every passing variant, so it
does not rank them; it cannot detect subtle quality loss, and **nobody has listened
to any output** — see `~/repos/voixful-models/2026-12/tts/samples/`. Palettized
weights do not speed up the GPU graph by themselves (expanded at load); the fp16
graph does. The decoder stays fp32 (upstream runs it fp32; not quantized).
"Mixers" = GDN `in_proj`, attention `wq`/`wkv`/`wo`/`gater` (upstream's 8-bit set);
router, latent projections, dense FFN and logits head stay fp16.

**Latency (shipped asset, GPU):** `step_zonos3` 10.9 ms, `prefill_zonos3_32` 24.3 ms,
`prefill_zonos3_8` 13.1 ms, `decode_zac_1` 6.9 ms, `decode_zac_15` 10.8 ms.
11.3 s of speech: warm total 2.45 s (RTF 0.22), **time to first audio 0.12 s warm**
(0.09 s after `prewarm()`, which itself takes 2.6 s); a fresh process with a
cached specialization: first audio 5.8 s (each function's first run compiles,
~1 s for step/prefill); first-ever specialization 31 s. Memory: phys footprint
≈1.1 GB (RSS reads 13–25 GB because it counts the mmapped weights / compiled cache).

## Deviations from the plan

- **Language does not enter the prompt.** Upstream's request language only picks
  the text normalizer and LACI heads; v1 has neither, so `--language` only picks
  the default voice. Text is read as written (no normalization: numbers and
  abbreviations are spoken however the model guesses).
- **Voices use the speaker-embedding row**, not upstream's server default for
  library voices (the raw 900-frame reference prefix, which would blow the
  context budget and needs the prefix codes path). ggml's default is also the
  embedding row.
- **Voices are `voices.bin` + an index in `zonos3.json`**, not a `voices/` folder.
- **Decoder buckets are a chunk graph with K/V-window state**, not overlap
  re-decoding: upstream's stream is stateful and exact, so re-decoding is
  unnecessary. iSTFT/mixer/resampler on the host from the start (plan risk 3).
- **Early partial-frame decode of the first chunk** (upstream default
  `stream_codebooks=1`) is mirrored: first audio after one generated row.
- **No 4-bit experts**: they failed the round trip; 6-bit is the smallest passing.

## Not in v1

Voice cloning (encoder + SSL teacher + speaker encoder), speaker CFG, steering /
emotion / LACI, speech editing, accents, the Rust text normalizer, the `full_mr`
decoder head. Sampling uses a seeded xoshiro stream, so a seed reproduces a take
on the same asset but not the Python reference's audio.

## License

Weights: Apache-2.0 (Zyphra/ZONOS3-Mini, Zyphra/ZAC-1) — retain attribution.
Upstream code read for the port: MIT. This conversion code: Apache-2.0.
