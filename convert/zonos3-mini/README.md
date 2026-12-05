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
- **MoE router in fp32** even in the fp16 graph: router norm weight, router matrix
  and `balancing_biases` stay fp32, and the top-2 selection and combine weights are
  computed in fp32, as upstream does (`Zonos3LM.cast` keeps the biases fp32;
  `_feed_forward` selects on `logits.float() − bias`). Assets before `-r3` ran the
  selection in fp16 (measured effect below).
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
`voices.bin` (27 pre-projected speaker rows), `codec.bin` (mixer + resampler kernel),
`silence.bin` (upstream's codes-only silence classifier, `registries/short_text.json`
"silence": int8 `[10, 4096]` + threshold; the engine uses it to find where speech
starts).

## Setup

```sh
uv venv -p 3.12 .venv && source .venv/bin/activate   # activate: coreai_opt's k-means JIT needs ninja on PATH
uv pip install -e .
uv pip install --pre "coreai-opt>=0.2.1" "pydantic>=2.6,<2.10" "torchao==0.15.0"  # torchao 0.18 needs torch>=2.11
export TORCH_EXTENSIONS_DIR=$PWD/.venv/torch_extensions
git clone https://github.com/Zyphra/ZONOS3-Mini ~/src/ZONOS3-Mini && git -C ~/src/ZONOS3-Mini checkout aaa1a9887046592759f950d60931141ff759a5ed
export ZONOS3_SRC=~/src/ZONOS3-Mini   # the upstream commit this port was written and measured against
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
    --output ~/repos/voixful-models/2026-12/tts/zonos3-mini-e6m8-fp16-r3.aimodel     # the shipped variant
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
| fp16, 6-bit experts + 8-bit mixers, fp16 router (previous asset) | 1358 MB | 15/15 | 6.37 dB (6.78 dB with the current engine) | 0.19–0.22 |
| **fp16, 6-bit experts + 8-bit mixers, fp32 router (shipped, `-r3`)** | **1359 MB** | **15/15** | 6.85 dB | **0.19–0.22** |
| (fp32, a different seed: natural take-to-take spread) | | 15/15 | 6.62 dB | |

The mel distance is within seed-to-seed spread for every passing variant, so it
does not rank them; it cannot detect subtle quality loss. Beyond the round trips, the only
quality check is one informal listening pass over eight samples of the shipped asset. Palettized
weights do not speed up the GPU graph by themselves (expanded at load); the fp16
graph does. The decoder stays fp32 (upstream runs it fp32; not quantized).
"Mixers" = GDN `in_proj`, attention `wq`/`wkv`/`wo`/`gater` (upstream's 8-bit set);
the router stays fp32, and the latent projections, dense FFN and logits head fp16
(`--rest palette8-all` would palettize those too, never the router).

**Shipped asset vs the reference, greedy, row for row** (the 422-row paragraph
`ref/en_greedy_long`, voice Wyatt, temperature 0, upstream fp32 CPU oracle): the
quantized assets do **not** stay on the reference trajectory. Both the previous
asset (fp16 router) and the shipped one (fp32 router) first differ at **generated
row 3** — the first rows with every codebook belonging to a generated frame;
codebook 0 = 520 in the reference, 3350 in both assets — and only ~2% of cells
match over the take afterwards (they end at 459 / 426 rows vs 422). The two assets
differ from each other from row 2. So the fp16 router did change the trajectory,
but the 6-/8-bit palettization moves it off the reference first, either way; the
422/422 exactness holds for the unquantized fp32 asset only. The quantized assets
are judged by the round trip above, not by parity. `-r2` (fp32 router, no
classifier sidecar) and `-r3` produce identical greedy rows.

**Latency (shipped asset, GPU, warm):** `step_zonos3` ≈ 11.5 ms per row with either
router precision (measured through the engine: 155–173-row takes, LM time minus the
two prefill calls, rounds 2–3 of `--prewarm --repeat 4`: 11.5 ms fp16 router,
11.6 ms fp32 router); previously measured: `prefill_zonos3_32` 24.3 ms,
`prefill_zonos3_8` 13.1 ms, `decode_zac_1` 6.9 ms, `decode_zac_15` 10.8 ms. RTF ≈
0.2–0.3 (one sentence per generation adds a prefill per sentence). **First audio is
now the first speech sample** (the engine trims each take's silent lead-in, below):
0.25 s warm for a one-sentence request ("Hello from your Mac.", 4 seeds; 0.28–0.61 s
for other texts, up to 0.9 s when a take opens on a long quiet stretch). Holding a
take until the classifier confirms its onset costs 0–0.14 s against the
amplitude-gate-only engine (12 text × seed cases, `--prewarm --repeat 3`, 3rd round:
median +0.01 s, 0.242 → 0.253 s on the short text, worst case 0.407 → 0.546 s where
the onset frame is 13). A fresh process with a cached specialization:
first audio 2.3–2.4 s; first-ever specialization ~30 s. Memory: phys footprint ≈
0.95–1.1 GB (RSS reads 13–25 GB because it counts the mmapped weights / compiled
cache).

## Engine: what each generation reads (Swift, `Zonos3Text` / `Zonos3SegmentState`)

The model was trained on single utterances. Several sentences in one generation
drift into invented sentences and loops (a 6-sentence, ~130-token paragraph as one
generation: two of six sentences invented at seed 3); one or two words alone run on
into words the text does not have (`"Yes."` → 4.9 s, `"No."` → 10.8 s of invented
speech). So:

- **Line breaks collapse** first (upstream's `collapse_line_breaks`, which runs even
  with normalization off): a whitespace run containing a line break or tab → one space.
- **One generation per sentence.** Enders `. ! ? …` (and `؟ ۔ । ॥`) followed by
  whitespace, full-width `。！？` always; closing quotes / brackets stay with their
  sentence; no split inside numbers (`3.5`), after abbreviations (`Dr.`, `e.g.`,
  `U.S.`, initials, `No. 5`) or before an all-lowercase continuation ("etc. and").
  A word with inner periods is an abbreviation only when every part is 1–2 letters
  (`z.B.`, `Ph.D.` — not `a.b@c.org.` or `2.0.`); words that are ordinary words in
  en/de/es/fr/it/pt (`mar`, `est`, `sept`, `ave`, months, …) count as abbreviations
  only before a number (`Mar. 5`); a next word with a capital inside (`iPhone`)
  starts a sentence.
- **Very short sentences merge** into the next sentence (else the previous one):
  at most 2 words and 4 tokens — upstream's short-text rule (`max_words` 2). So do
  pieces without a letter or digit (`…`). A request with nothing speakable at all
  throws `SynthesisError.noSpeech` before generating.
- **Hard split** of anything still over 160 tokens (the context limit: prompt +
  1024 frames ≤ 1536 rows), on grapheme boundaries by token count, cut back to the
  last whitespace / punctuation when that keeps half the piece. 840 Chinese
  characters without punctuation: 8 generations, all ending on end-of-audio, 165 s,
  content correct by STT (before: one prompt of 1000+ rows, silently truncated after
  379 frames / 24.7 s).
- **Pause between sentences: 0.2 s of silence** (emitted with the next sentence's
  first audio, so a sentence that fails leaves no trailing pause). Upstream has no in-model gap; its
  studio speaks a pasted script one sentence per take with 0.35 s between takes
  (`studio/src/state/lines.ts`, `DEFAULT_GAP`). Each take here already ends on its
  own trailing silence, so the measured pauses between sentences are 0.39–0.71 s
  (−50 dBFS gate; take tail + 0.2 s + at most 0.15 s of kept lead-in).
- **Length cap** (always on): `ceil(15 × spokenBytes / 6.55) + 15` frames, plus 9
  rows for the delay pattern, counted from **speech onset**. Neither the cap nor the
  frame budget cuts the 11-row countdown after end-of-audio (it completes the
  frames before the EOS; `"Good morning."` seed 1 had its last 9 frames, 0.53 s,
  dropped when the cap fell inside it). 6.55 B/s is the lowest
  `speaking_rate` edge (only the slowest 1/30 of training speech is slower); halved
  when the request asks for bucket 0. `spokenBytes` counts ASCII digits as 5 bytes
  and `% $ € £ ¥ & @ # + = § °` as 6: text is not normalized, so "555 0199 … May
  21" is read digit by digit and measured 4.3 B/s until digits were weighted.
  Calibration (uncapped takes): the slowest stock voice on English, Morgana, 9.3–10.5
  B/s; 19 voices 10.5–18 B/s; Japanese 7.2–13.7 B/s (English voices), Chinese
  16–18, Korean 16–17, Hindi 29–32, Telugu 36–40 B/s; numbers-heavy sentences
  run on Morgana within their weighted cap; bucket 0 requested: 8.8–9.7 B/s (Morgana, Wyatt). A cap
  stop is silent (a run-on, cut); a stop on the context / 1024-frame budget before
  end-of-audio throws `Zonos3IncompleteError` (`SynthesisError.incomplete`) after the
  audio produced so far — `voixful speak` writes the audio, prints the error and
  exits 1.
- **Speech onset, speechless takes, lead-in.** Upstream's codes-only silence
  classifier (bundled `silence.bin`; an asset converted without it is refused at
  load: "this asset predates the silence classifier; re-convert with
  convert/zonos3-mini") marks the first voiced frame. A take silent for 2 s, or
  ending without a voiced frame, is regenerated with another seed (at most 2
  retries, upstream's `max_retries`): `"Yes."` seed 2 and `"Okay, thanks."` seed 1
  produced nothing / 3 s of silence on the first take. A take's audio is **held
  until the classifier has found its onset** (frame g is classified once row g + 9
  exists), so a rejected take is never audible, however noisy. If every take of a
  sentence is speechless, the audio of the sentences before it is delivered and
  the stream ends with `SynthesisError.noSpeech` naming the sentence; `voixful
  speak` writes / plays what it has (no WAV when there is nothing), prints the
  error and exits 1. A take's silent lead-in (0.7–1.5 s for short texts, ≈ −85
  dBFS) is trimmed to 0.15 s before the first sample above −44 dBFS. The swap and
  retry logic runs in `Zonos3SegmentRunner` behind injectable row / decode
  closures, so it is unit-tested without an asset.

**Short texts on their own remain a limitation.** Upstream fixes them
(`tts/short_text.py`) by generating `text + pause marker + filler sentence` and
cutting where the *reading position* (LACI alignment heads) reaches the filler.
This port has neither the alignment heads nor the pause-marker text rows, so that
is not built. A short sentence next to another is merged into it; a short text alone
is capped. Measured (voice Wyatt, seeds 1/2/3, Qwen3-ASR 0.6B transcripts):

| Text | Before (one take, no cap) | After: duration | After: transcript |
|---|---|---|---|
| `Yes.` | 4.9 s "Yes, Mount C A. I found." | 1.79 / 1.80 / 1.80 s | "Yes, mapus." / (none) / "He's a so." |
| `Okay, thanks.` | 14.7 s (transcript "Okay, thanks.") | 1.13 / 2.84 / 3.12 s | "Okay, thanks." / "Okay, thanks. I hear." / "Okay, thanks." |
| `No.` | 10.8 s "No, but still, nine second is okay. Not sure." | 1.59 / 1.60 / 1.57 s | "No." / "Weibo" / "No, of course." |

Also seen once: an English voice (Cillian) on kanji-heavy Japanese ended the take
after 0.2 s (an immediate end-of-audio, 3/3 seeds); the cap cannot help there.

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
  `stream_codebooks=1`) is mirrored; the lead-in trim then holds the samples until
  speech starts.
- **Text planning, length cap, speechless-take retry and lead-in trim** (above) are
  this port's, not upstream's: upstream relies on its server-side short-text path
  and serves one request per text.
- **No 4-bit experts**: they failed the round trip; 6-bit is the smallest passing.

## Not in v1

Voice cloning (encoder + SSL teacher + speaker encoder), speaker CFG, steering /
emotion / LACI, speech editing, accents, the Rust text normalizer, the `full_mr`
decoder head. Sampling uses a seeded xoshiro stream, so a seed reproduces a take
on the same asset but not the Python reference's audio.

## License

Weights: Apache-2.0 (Zyphra/ZONOS3-Mini, Zyphra/ZAC-1) — retain attribution.
Upstream code read for the port: MIT. This conversion code: Apache-2.0.
