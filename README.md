<div align="center">

# Voixful

**On-device speech-to-text for Apple Silicon, with an API shaped like Apple's `SpeechAnalyzer`.**

19 converted models · 10 backends · runs on the GPU through Core AI · nothing leaves the Mac

[![Release](https://img.shields.io/github/v/release/AustinJiangH/voixful?color=brightgreen)](https://github.com/AustinJiangH/voixful/releases)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
![Platform: macOS 27+ · Apple Silicon](https://img.shields.io/badge/platform-macOS%2027%2B%20·%20Apple%20Silicon-lightgrey.svg)
![Swift 6](https://img.shields.io/badge/Swift-6-orange.svg)
[![Models on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-18%20models-yellow)](https://huggingface.co/AustinJiangH)

[Quick start](#quick-start) · [Models](#models) · [Languages](#languages-and-auto-detect) · [Swift API](#using-the-swift-api) · [Performance](#performance) · [License](#license-dual)

</div>

---

Voixful mirrors Apple's `SpeechAnalyzer` / `SpeechTranscriber`, so adopting it is a
near-mechanical rename, but it runs the model **you** choose, fully on device, through
**Core AI** (the WWDC 2026 framework that succeeds Core ML for custom models).

- **One API, many models.** Every backend conforms to the same `Transcribing` protocol. The backend is detected from the model file, so the same `transcribe` and `mic` commands work for all of them.
- **Live dictation and files.** Nemotron streams natively, with partials while you speak. Every other model gets live microphone support through a shared wrapper.
- **Multilingual.** From English-only models at 10–50 ms per pass to 99-language Whisper, with automatic language detection on Cohere Transcribe 2 and Nemotron 3.5.
- **Fast on the GPU.** The shipped models store int8 weights and run fp16 on the GPU. Most are faster than the same model under MLX on the same Mac ([Speed against MLX](#speed-against-mlx)).
- **Ready-made downloads.** Converted models are hosted on [Hugging Face](https://huggingface.co/AustinJiangH); the conversion pipelines are in [`convert/`](convert/).

## Quick start

```sh
# 1. Build the command-line tool
git clone https://github.com/AustinJiangH/voixful.git && cd voixful
swift build -c release

# 2. Download a model from Hugging Face (858 MB; needs the `hf` CLI)
hf download AustinJiangH/voixful-nemotron-speech-streaming-en-0.6b \
  --local-dir ~/.cache/voixful/models/nemotron-speech-streaming-en-0.6b-v2.aimodel

# 3. Dictate, or transcribe a file
.build/release/voixful mic        --model ~/.cache/voixful/models/nemotron-speech-streaming-en-0.6b-v2.aimodel
.build/release/voixful transcribe clip.wav --model ~/.cache/voixful/models/nemotron-speech-streaming-en-0.6b-v2.aimodel
```

Each Hugging Face repo holds the contents of one `.aimodel` directory at its root, so
download it into a folder whose name ends in `.aimodel` (the registry's asset name is
`<model id>-v2.aimodel`). Models live in `~/.cache/voixful/models`, the registry's default
folder (`ModelRegistry.downloadDirURL`). `voixful transcribe` detects the backend from
the model; override with
`--backend nemotron|parakeet|cohere|granite|canary|whisper|qwen3|turboctc|granite5|cohere2`
if needed.

> [!NOTE]
> **Requirements:** an Apple Silicon Mac, macOS 27 or later, and a Swift 6 toolchain
> (Xcode 27). Core AI is pre-release: models must be exported with
> **coreai-torch ≥ 0.4.1** (older exports fail to load from macOS 27 beta 3 on).

Prefer an app? [PrivoVoice](https://github.com/AustinJiangH/PrivoVoice) is a
push-to-talk dictation app for macOS built on Voixful.

## Models

All converted models live at **[huggingface.co/AustinJiangH](https://huggingface.co/AustinJiangH)**.

| Model | Download size | Languages | Longest single pass | Good for | Hugging Face |
|---|---|---|---|---|---|
| **Nemotron Streaming** | 858 MB | English | no limit (streams) | Lowest-latency dictation: words appear while you speak | [🤗 `voixful-nemotron-speech-streaming-en-0.6b`](https://huggingface.co/AustinJiangH/voixful-nemotron-speech-streaming-en-0.6b) |
| **Nemotron 3.5 Streaming** | 975 MB | 40 locales, auto-detect | no limit (streams) | Streaming dictation beyond English | [🤗 `voixful-nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/AustinJiangH/voixful-nemotron-3.5-asr-streaming-0.6b) |
| **Parakeet TDT v2** | 786 MB | English | 30 s | Small and fast (~35–55 ms passes) | [🤗 `voixful-parakeet-tdt-0.6b-v2`](https://huggingface.co/AustinJiangH/voixful-parakeet-tdt-0.6b-v2) |
| **Parakeet TDT v3** | 845 MB | 25 European languages | 30 s | Small, fast, multilingual | [🤗 `voixful-parakeet-tdt-0.6b-v3`](https://huggingface.co/AustinJiangH/voixful-parakeet-tdt-0.6b-v3) |
| **Granite TurboCTC** | 566 MB | English | 30 s | Fastest passes (~10–20 ms) | [🤗 `voixful-granite-speech-5.0-470m-turboctc`](https://huggingface.co/AustinJiangH/voixful-granite-speech-5.0-470m-turboctc) |
| **Granite Speech NAR** | 2.9 GB | en, fr, de, es, pt | 32 s | Accurate live and file transcription | [🤗 `voixful-granite-speech-4.1-2b-nar`](https://huggingface.co/AustinJiangH/voixful-granite-speech-4.1-2b-nar) |
| **Granite Speech 5.0** | 2.7 GB | en, fr, de, es, pt, ja | 36 s | Punctuated file transcripts | [🤗 `voixful-granite-speech-5.0-2b`](https://huggingface.co/AustinJiangH/voixful-granite-speech-5.0-2b) |
| **Cohere Transcribe 2 Nano** | 610 MB | 14 languages, auto-detect | 35 s | Multilingual dictation under 1 GB of memory | [🤗 `voixful-cohere-transcribe-2.0-nano`](https://huggingface.co/AustinJiangH/voixful-cohere-transcribe-2.0-nano) |
| **Cohere Transcribe 2** | 2.4 GB | 14 languages, auto-detect | 35 s | Top accuracy in 14 languages (WER 4.97) | [🤗 `voixful-cohere-transcribe-2.0`](https://huggingface.co/AustinJiangH/voixful-cohere-transcribe-2.0) |
| **Cohere Transcribe (03-2026)** | 1.5 GB | 14 languages | 15 s | Superseded by Cohere Transcribe 2 | convert it yourself (gated upstream) |
| **Canary-Qwen** | 3.3 GB | English | 36 s | Punctuated transcripts, optional markdown bullets | [🤗 `voixful-canary-qwen-2.5b`](https://huggingface.co/AustinJiangH/voixful-canary-qwen-2.5b) |
| **Qwen3-ASR 0.6B** | 981 MB | 52 languages | 30 s | Wide language coverage, files | [🤗 `voixful-qwen3-asr-0.6b`](https://huggingface.co/AustinJiangH/voixful-qwen3-asr-0.6b) |
| **Qwen3-ASR 1.7B** | 2.4 GB | 52 languages | 30 s | Wide language coverage, files | [🤗 `voixful-qwen3-asr-1.7b`](https://huggingface.co/AustinJiangH/voixful-qwen3-asr-1.7b) |
| **Whisper Base** | 147 MB | 99 languages | 30 s | Tiny multilingual baseline | [🤗 `voixful-whisper-base`](https://huggingface.co/AustinJiangH/voixful-whisper-base) |
| **Whisper Base English** | 147 MB | English | 30 s | Tiny English baseline | [🤗 `voixful-whisper-base.en`](https://huggingface.co/AustinJiangH/voixful-whisper-base.en) |
| **Whisper Small** | 414 MB | 99 languages | 30 s |  | [🤗 `voixful-whisper-small`](https://huggingface.co/AustinJiangH/voixful-whisper-small) |
| **Whisper Medium** | 1.2 GB | 99 languages | 30 s |  | [🤗 `voixful-whisper-medium`](https://huggingface.co/AustinJiangH/voixful-whisper-medium) |
| **Whisper Large v3 Turbo** | 1.5 GB | 99 languages | 30 s | Best Whisper speed/accuracy balance | [🤗 `voixful-whisper-large-v3-turbo`](https://huggingface.co/AustinJiangH/voixful-whisper-large-v3-turbo) |
| **Whisper Large v3** | 2.4 GB | 99 languages | 30 s | Most accurate Whisper | [🤗 `voixful-whisper-large-v3`](https://huggingface.co/AustinJiangH/voixful-whisper-large-v3) |

**Which one?** Nemotron for the lowest-latency English dictation. Cohere Transcribe 2 for
top accuracy in many languages. Parakeet v2 or Granite TurboCTC for the
smallest, fastest English models. Granite Speech 5.0 or Canary-Qwen when you want
punctuated, capitalized transcripts of files.

**Audio length.** Most models take a fixed amount of audio per pass (the *Longest single pass* column). That does not limit how much you can transcribe: longer files are split at quiet moments and the text is joined, and live dictation freezes the first part and keeps going, so nothing is cut off. The catch is that a split can land mid-sentence if there is no pause, and anything decided per pass, such as automatic language detection, is decided again for each piece. The same value is in the registry as `singlePassWindowSeconds`.

**Streaming vs. live mic.** Only Nemotron streams natively: its encoder is cache-aware, so
words appear *while* you speak. Every other backend is full-context. `mic` still works,
because the live wrapper re-transcribes the growing utterance and commits chunks at silence
gaps, but the refresh rate is that model's full-pass latency. A refresh also fires when the
speaker pauses for 300 ms. If only silence follows the last refresh, `finalize()` reuses it
instead of running another pass, so releasing the key after a pause returns the text
immediately.

<details>
<summary><b>Architectures, upstream checkpoints and error rates</b></summary>

<br>

| Model | Params | Architecture | Native streaming | Live mic | Languages | WER¹ |
|---|---|---|---|---|---|---|
| **Nemotron** `nvidia/nemotron-speech-streaming-en-0.6b` | 0.6 B | cache-aware streaming RNN-T | **yes** — partials every ~0.7 s while you speak | best latency | English only | 5.73 |
| **Nemotron 3.5 ASR** `nvidia/nemotron-3.5-asr-streaming-0.6b` | 0.6 B | cache-aware streaming RNN-T + language-ID prompt (same `VoixfulNemotronStreaming` backend) | **yes** | best latency | **40 locales** (19 transcription-ready); `--language <locale>` or `--language auto` | —⁴ |
| **Parakeet v2** `nvidia/parakeet-tdt-0.6b-v2` | 0.6 B | full-context TDT | no (re-transcribe partials) | great (~35–55 ms passes) | English only | 5.39 |
| **Parakeet v3** `nvidia/parakeet-tdt-0.6b-v3` | 0.6 B | full-context TDT | no (re-transcribe partials) | great (~40–70 ms passes) | **25 languages** (European incl. en/de/fr/es/it/pt/pl/uk/ru…) | 5.66 |
| **Granite NAR** `ibm-granite/granite-speech-4.1-2b-nar` | 2.2 B | CTC + single-pass LLM editor (no decode loop) | no (re-transcribe partials) | great (~70–130 ms passes, v2 asset) | **en, fr, de, es, pt** | 4.95 (best) |
| **Granite TurboCTC** `ibm-granite/granite-speech-5.0-470m-turboctc` | 0.47 B | block-attention conformer + CTC (one graph, no decode loop) | no (re-transcribe partials) | great (~10–20 ms passes, v2 asset) | English only (v2 asset cased and punctuated; the palette4 asset is lowercase, no punctuation) | 5.00 |
| **Cohere Transcribe** `CohereLabs/cohere-transcribe-03-2026` | 2 B | attention encoder-decoder | no (re-transcribe partials) | ok (~0.3 s passes) | **14 languages** | 5.20 |
| **Canary-Qwen** `nvidia/canary-qwen-2.5b` | 2.5 B | SALM: Conformer + Qwen3-1.7B | no (re-transcribe partials) | ~0.3 s (10 s clip) / ~0.5 s (25.7 s) passes | English only | 5.06 |
| **Whisper** `openai/whisper-base` (also base.en, small, medium, large-v3-turbo, large-v3) | 74 M–1.55 B | attention encoder-decoder (fixed 30 s window) | no (re-transcribe partials) | good (v2 assets: ~0.04 s (base) to ~0.41 s (large-v3) per 25.7 s pass) | **multilingual** (99 languages; base.en English only) | 7.44–12.8² |
| **Granite Speech 5.0** `ibm-granite/granite-speech-5.0-2b` | 2 B | SALM: block-attention Conformer + Q-Former + Granite-4.0-1B LLM | no (re-transcribe partials) | ok (v2 asset: ~0.33 s / ~0.63 s per 10 / 25.7 s pass) — prefer for files | **en, fr, de, es, pt, ja** — punctuated + capitalized, auto language ID | 5.06⁵ |
| **Qwen3-ASR** `Qwen/Qwen3-ASR-0.6B` / `-1.7B` | 0.6 B / 1.7 B | SALM: audio encoder + Qwen3 decoder | no (re-transcribe partials) | fast (v2 assets: ~0.24 s / ~0.50 s per 25.7 s pass) | **multilingual** (52 languages) | 5.76³ |
| **Cohere Transcribe 2** `CohereLabs/cohere-transcribe-2.0-nano` / `cohere-transcribe-2.0` | 0.45 B / 2 B | attention encoder-decoder (FastConformer + GQA decoder) | no (re-transcribe partials) | good (v2 assets: ~0.055 s / ~0.12 s on a 10 s clip, ~0.094 s / ~0.19 s on 25.7 s) | **14 languages**, punctuated; `--language <locale>` or `--language auto` (detects per ~30 s pass; a language switch inside one pass can lose a sentence⁶) | 5.77 / 4.97⁶ |

¹ Open ASR Leaderboard mean WER (lower is better), for the source checkpoints.
² Whisper WER is size-dependent: base 12.8, base.en 10.33, small 9.8, medium 8.6, large-v3-turbo 7.83, large-v3 7.44 (published English WERs per checkpoint).

³ Qwen3-ASR WER is the reported Qwen3-ASR-1.7B multilingual average; the 0.6B variant is not yet on the leaderboard. The v2 assets (`convert/qwen3-asr --graph v4`, 981 MB / 2.4 GB) run on the GPU: exact fp16 audio encoder, a right-sized prompt prefill per window and the whole greedy decode as one in-graph loop, all LLM weights int8 (int4 builds lose too much parity), with an exact two-stage lm_head argmax. Text-identical to the upstream fp32 transcribe on 42/49 (0.6B) and 45/49 (1.7B) FLEURS clips in 14 languages, against 25 / 33 for mlx-audio's best (8-bit) builds; the old 0.x palette4 assets' encoder graph departs from upstream (2/49, 1/49; convert/qwen3-asr README).

⁴ Nemotron 3.5 ASR isn't on the Open ASR Leaderboard; upstream reports FLEURS en-US WER 7.91 (1.12 s chunks), so for English-only use prefer the English Nemotron. The v2 asset (`convert/nemotron-streaming` `convert_v2`, 975 MB: fp16 encoder graph, int8-b32 feed-forward/conv weights, fp16 attention) replaces the palette asset (`--palette-scope ff`), which made 133 word errors on 23 FLEURS English clips against 80 for v2, 81 for mlx-audio and 80 for upstream NeMo fp32. Pick the language with `--language de-DE` etc., or `--language auto` (also `und`/`mul`). The `<xx-YY>` tags the model emits are stripped from the text, and in auto mode the detected tag is reported as `TranscriptionResult.detectedLanguage` (and as `language` in `transcribe --format json`). The model only emits the tag after sentence-final punctuation, so short clips may report none.

⁵ Granite Speech 5.0 is **converted and validated on-device** (`convert/granite-speech-5 --graph v2`, `granite-speech-5.0-2b-v2.aimodel`, 2.7 GB; published on Hugging Face as `AustinJiangH/voixful-granite-speech-5.0-2b`). fp16 activations and int8 weights (one scale per 32 input channels) in the encoder and the LLM; it runs on the GPU, and each pass is one dispatch that splices the prompt, prefills it and runs the whole greedy decode as an in-graph while loop. Text-identical to the upstream fp32 transcribe on 30/33 clips (23 English + 10 fr/de/es/pt/ja; the old palette4 asset: 21/33). Warm pass on M5 Pro: 333 ms for a 10 s clip, 633 ms for 25.7 s (mlx-audio bf16: 594 / 1139 ms). Peak footprint 0.82 GB. WER 5.06 is the Open ASR Leaderboard mean reported on the model card.

⁶ Cohere Transcribe 2 (released 2026-12-07, Apache-2.0) — **converted and validated on-device** (`convert/cohere-transcribe-2`; `cohere-transcribe-2.0-nano-v2.aimodel` 610 MB, `cohere-transcribe-2.0-v2.aimodel` 2.4 GB; published on Hugging Face as `AustinJiangH/voixful-cohere-transcribe-2.0-nano` and `AustinJiangH/voixful-cohere-transcribe-2.0`). The published v2 builds have a fused-op int8 encoder with six windows (5–35 s), an fp16 decoder that emits 8 tokens per dispatch with prompt prefill, and word-timestamp heads (`--timestamps`, `--format srt|vtt`). On the upstream test clips (2 FLEURS clips × 14 languages + the en fixture) the 2.0 asset is token-identical to upstream transformers on 29/29 and Nano on 28/29 (one Chinese "。" → "，"), and both are faster than mlx-audio on the same machine ("Fast encoder (v2)" in `convert/cohere-transcribe-2`). The first builds (palette8, 0.5.0) still load. Transcripts default to the model's `clean` mode (no fillers/repetitions; `VOIXFUL_COHERE2_MODE=verbatim` for upstream's verbatim). **Language:** the locale picks the decoder's language token; `--language auto` / `Locale.autoDetect` lets the model detect it, separately in every pass (each ~30 s long-form chunk, each live refresh). **Limit: a language switch inside one pass can lose a whole sentence** — upstream transformers does the same; auto works best when each language runs for a while (tens of seconds). On an 81 s en→de→ja→fr→zh recording (10/10/10/24/25 s), auto dropped the English and the Japanese sentence on both sizes in batch, because the first ~31 s pass holds three languages and the model kept only the German (upstream: identical); the French and Chinese, each alone in a pass, came out right. A locale outside the 14 languages (e.g. `ru-RU`) is not an error: it silently falls back to auto-detect (`Cohere2Engine.isSupported(_:)` tells you); `yue` (Cantonese) and `cmn` map to the single Chinese token, trained on Mandarin. The default stays **explicit** (the locale), by measurement: on ≥10 s single-language clips auto matches explicit (Nano 26/29, 2.0 28/29 token-identical to upstream auto), but on 1–3.5 s phrases auto mis-detects (mixed error rate Nano 0.50 / 2.0 0.22 vs 0.09 / 0.04 explicit — e.g. German or Korean phrases in the wrong language) and on 3–5 s intra-sentence code-switching explicit was also better (0.25 / 0.19 vs 0.41 / 0.35 auto). Auto shines on long recordings whose language changes about as often as the passes (a 75 s en→de→fr clip with one language per pass is fully correct in auto, also live). The model reports no detected language, so `detectedLanguage` stays nil. See `convert/cohere-transcribe-2/README.md` for the full measurements and limits.

</details>

## Languages and auto-detect

Pick the language with `--language <locale>` (for example `--language de-DE`), or let the
model detect it with `--language auto` (in Swift, `Locale.autoDetect`). Auto-detect is
supported by **Cohere Transcribe 2** and **Nemotron 3.5**; a named language is the default.

```sh
voixful transcribe interview.wav --model cohere-transcribe-2.0-v2.aimodel --language auto
```

> [!IMPORTANT]
> **Limits of auto-detect on Cohere Transcribe 2, as measured:**
> - It detects separately in each pass of about 30 seconds, so a recording that changes
>   language every so often comes out right (a 75 s English → German → French clip was
>   fully correct).
> - **A language switch inside one pass can lose a whole sentence.** Cohere's own code
>   behaves the same. It works best when each language runs for tens of seconds.
> - Phrases under about 4 seconds are detected less reliably than with a named language.
> - The model does not report which language it detected.

Details and the full measurements are in
[`convert/cohere-transcribe-2/README.md`](convert/cohere-transcribe-2/README.md).

## Using the Swift API

Add the package as a dependency and import the brand core plus the backend
target(s) you want:

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/AustinJiangH/voixful.git", from: "0.7.1"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "VoixfulSpeech", package: "voixful"),
        .product(name: "VoixfulNemotronStreaming", package: "voixful"),
    ]),
]
```

The surface mirrors Apple's `SpeechAnalyzer` / `SpeechTranscriber`: build a
`Transcribing` module, hand it to a `VoixfulAnalyzer`, feed `AnalyzerInput`
buffers, and read `TranscriptionResult`s off the module's `results` stream.

```swift
import VoixfulSpeech
import VoixfulNemotronStreaming

let transcriber = try NemotronStreamingTranscriber(
    modelURL: URL(fileURLWithPath: "nemotron-speech-streaming-en-0.6b-v2.aimodel"),
    locale: Locale(identifier: "en-US"),
    mode: .streaming,
    reportingOptions: [.volatileResults],   // emit partials while you speak
    attributeOptions: [.audioTimeRange]
)
let analyzer = VoixfulAnalyzer(modules: [transcriber])

// Read results concurrently with feeding audio.
let reader = Task {
    for try await result in transcriber.results where result.isFinal {
        print(String(result.text.characters))
    }
}

let (inputs, input) = AsyncStream<AnalyzerInput>.makeStream()
try await analyzer.start(inputSequence: inputs)
input.yield(AnalyzerInput(buffer: pcmBuffer, bufferStartTime: .zero))
input.finish()
try await analyzer.finalizeAndFinishThroughEndOfInput()
_ = try await reader.value
```

Every backend conforms to the same `Transcribing` protocol, so switching models
is a near-mechanical rename — swap `NemotronStreamingTranscriber` for
`ParakeetTDTTranscriber`, `CohereTranscriber`, `Cohere2Transcriber`, `GraniteTranscriber`,
`TurboCTCTranscriber`, `Granite5Transcriber`, `CanaryTranscriber`, `Qwen3ASRTranscriber`,
or `WhisperTranscriber` (each in its own product). Core types live in
`VoixfulSpeech`: `VoixfulAnalyzer`, the `VoixfulSpeechModule` / `Transcribing`
protocols, `AnalyzerInput`, `TranscriptionResult`, `ReportingOption`,
`ResultAttributeOption`. `VoixfulCLI/main.swift` is a full worked example.

## Package layout

The Swift package layers the engines behind one model-agnostic façade:

- **`VoixfulSpeech`** — the brand core (model-agnostic): `VoixfulAnalyzer`, the
  `VoixfulSpeechModule` / `Transcribing` protocols, `AnalyzerInput`,
  `TranscriptionResult`. Depends on no model.
- **`VoixfulEngine`** — the engines themselves, organized per architecture under
  `Nemotron/`, `Parakeet/`, `Cohere/`, `Granite/`, `Granite5/`, `TurboCTC/`, `Canary/`, `Whisper/`, `Qwen3ASR/`, `Cohere2/`, and `Shared/`.
- **`VoixfulNemotronStreaming`** / **`VoixfulParakeetTDT`** / **`VoixfulCohereTranscribe`**
  / **`VoixfulGraniteNAR`** / **`VoixfulGraniteTurboCTC`** / **`VoixfulCanaryQwen`** / **`VoixfulWhisper`**
  / **`VoixfulQwen3ASR`** / **`VoixfulGraniteSpeech5`** / **`VoixfulCohereTranscribe2`** — thin
  per-architecture façade targets, each exposing a `Transcribing` conformer over its engine.
- **`VoixfulFullContext`** — the live-mic wrapper for the non-streaming backends
  (`LiveFullContextTranscriber`): re-transcribes the growing utterance on a
  throttle and commits at silence gaps, giving Parakeet/Cohere/Granite/Canary a
  streaming-like `mic` experience.
- **`VoixfulTUI`** — a reusable live-mic terminal UI (used by the CLI; works for
  any backend).
- **`VoixfulCLI`** — the `voixful` executable: `transcribe`, `mic`, `languages`.
- **`convert/`** — the Python pipelines that produce the Core AI `.aimodel` assets
  (upstream checkpoint → `torch.export` → `coreai_torch`), one dir per model, incl.
  **encoder compression**.

<details>
<summary><b>Repository tree</b></summary>

```
voixful/
├── Package.swift
├── LICENSE                     # Apache-2.0 (code only)
├── NOTICE                      # attributions (incl. the model-weights split)
├── MODEL_CARD.md               # for the Hugging Face model upload
├── Sources/
│   ├── VoixfulSpeech/          # brand core (analyzer + protocols + types)
│   ├── VoixfulTUI/             # reusable live-mic terminal UI
│   ├── VoixfulEngine/          # engines: Nemotron/ Parakeet/ Cohere/ Granite/ Granite5/ TurboCTC/ Canary/ Whisper/ Qwen3ASR/ Cohere2/ Shared/
│   ├── VoixfulNemotronStreaming/   # NemotronStreamingTranscriber : Transcribing
│   ├── VoixfulParakeetTDT/         # ParakeetTDTTranscriber : Transcribing
│   ├── VoixfulCohereTranscribe/    # CohereTranscriber : Transcribing
│   ├── VoixfulGraniteNAR/          # GraniteTranscriber : Transcribing
│   ├── VoixfulGraniteTurboCTC/     # TurboCTCTranscriber : Transcribing
│   ├── VoixfulCanaryQwen/          # CanaryTranscriber : Transcribing
│   ├── VoixfulWhisper/             # WhisperTranscriber : Transcribing
│   ├── VoixfulQwen3ASR/            # Qwen3ASRTranscriber : Transcribing
│   ├── VoixfulCohereTranscribe2/   # Cohere2Transcriber : Transcribing
│   ├── VoixfulGraniteSpeech5/      # Granite5Transcriber : Transcribing
│   ├── VoixfulFullContext/         # LiveFullContextTranscriber (live mic for the above)
│   └── VoixfulCLI/             # `voixful` executable
├── convert/                    # model conversion, one dir per model
│   ├── nemotron-streaming/     # NeMo → coreai_torch → .aimodel (+ --quantize)
│   ├── parakeet-tdt/           # full-context TDT pipeline
│   ├── cohere-transcribe/      # attention encoder-decoder pipeline
│   ├── granite-speech/         # CTC + single-pass LLM editor (NAR) pipeline
│   ├── canary-qwen/            # SALM (Conformer + Qwen3) pipeline
│   ├── granite-speech-5/       # SALM (Conformer + Q-Former + Granite LLM) pipeline
│   ├── qwen3-asr/              # SALM (audio encoder + Qwen3) pipeline (0.6B + 1.7B)
│   ├── cohere-transcribe-2/    # AED (FastConformer + GQA decoder) pipeline (Nano + 2.0)
│   └── whisper/                # attention encoder-decoder pipeline (fixed 30 s)
├── Tests/ · scripts/ · fixtures/
```

</details>

## Building & testing

```sh
swift build -c release          # build the package + the `voixful` CLI
swift test                      # unit tests (fixture-gated tests XCTSkip when
                                # the .aimodel / audio fixtures are absent — see
                                # fixtures/README.md, so a clean checkout passes)
scripts/verify-backends.sh      # end-to-end smoke across the installed backends
```

## Compression

The 0.x assets were 4-bit palettized. The table below is the original Nemotron
measurement that led to that choice (`convert.py --quantize`, M5 Pro, `sample.wav`,
streaming, old toolchain):

| Variant | Disk | Runtime RAM | Speed | Transcript |
|---|---|---|---|---|
| FP16 | 2.3 GB | 4.63 GB | 0.62 s | ✅ |
| INT8 (linear) | 619 MB | 4.63 GB | 0.67 s | ✅ |
| **4-bit palettization** | **328 MB** | **0.66 GB** | **0.37 s** | ✅ |

The shipped `<id>-v2.aimodel` builds replace palettization with int8 weights (one
scale per 32 input channels, `--quantize int8-b32` or the converter's equivalent) and
fp16 activations on the GPU. The palette4 builds lost accuracy (for example, Nemotron
made 349 word errors on 23 FLEURS English clips against 62 for the v2 asset) and were
slower than the v2 builds. Each `convert/<model>/README.md` has the per-model numbers.

## Performance

### Speed against MLX

Same Mac (M5 Pro, 64 GB), same clips, both on the GPU, model kept loaded. Median
of 10 warm runs after 2 discarded; time is one full transcription pass, in
milliseconds. Measured 2026-12-09 with Voixful 0.7.0 and mlx-audio 0.6.10.

| Model | Clip | Voixful (Core AI) | MLX | Voixful is |
|---|---|---|---|---|
| Cohere Transcribe 2 Nano | 10.0 s | **54.9 ms** | 58.6 ms | 6% faster |
| Cohere Transcribe 2 Nano | 25.7 s | **94.3 ms** | 101.3 ms | 7% faster |
| Cohere Transcribe 2 (2B) | 10.0 s | **120.2 ms** | 126.8 ms | 5% faster |
| Cohere Transcribe 2 (2B) | 25.7 s | **191.7 ms** | 228.2 ms | 16% faster |
| Parakeet TDT v2 | 10.0 s | **33.2 ms** | 85.3 ms | 61% faster |
| Parakeet TDT v2 | 25.7 s | **52.3 ms** | 156.4 ms | 67% faster |
| Parakeet TDT v3 | 10.0 s | **39.8 ms** | 89.9 ms | 56% faster |
| Parakeet TDT v3 | 25.7 s | **66.8 ms** | 169.1 ms | 60% faster |
| Whisper Large v3 Turbo | 10.0 s | **124.8 ms** | 155.3 ms | 20% faster |
| Whisper Large v3 Turbo | 25.7 s | **156.4 ms** | 177.2 ms | 12% faster |
| Whisper Base | 10.0 s | **25.3 ms** | 31.1 ms | 19% faster |
| Whisper Base | 25.7 s | **39.2 ms** | 46.1 ms | 15% faster |
| Whisper Base English | 10.0 s | **26.8 ms** | 28.0 ms | 4% faster |
| Whisper Base English | 25.7 s | **43.4 ms** | 46.6 ms | 7% faster |
| Whisper Small | 10.0 s | **59.0 ms** | 71.1 ms | 17% faster |
| Whisper Small | 25.7 s | **91.4 ms** | 102.9 ms | 11% faster |
| Whisper Medium | 10.0 s | **142.1 ms** | 170.5 ms | 17% faster |
| Whisper Medium | 25.7 s | **232.3 ms** | 257.3 ms | 10% faster |
| Whisper Large v3 | 10.0 s | **258.7 ms** | 302.7 ms | 15% faster |
| Whisper Large v3 | 25.7 s | **409.6 ms** | 427.0 ms | 4% faster |
| Granite TurboCTC | 10.0 s | **10.1 ms** | 14.0 ms | 28% faster |
| Granite TurboCTC | 25.7 s | **21.5 ms** | 23.7 ms | 9% faster |
| Granite Speech NAR | 10.0 s | **68.5 ms** | 72.4 ms | 5% faster |
| Granite Speech NAR | 25.7 s | **133.3 ms** | 151.3 ms | 12% faster |
| Granite Speech 5.0 2B | 10.0 s | **333.1 ms** | 594.3 ms | 44% faster |
| Granite Speech 5.0 2B | 25.7 s | **633.3 ms** | 1139.2 ms | 44% faster |
| Nemotron Streaming (English) | 10.0 s | **46.6–47.0 ms** | 222–224 ms | 79% faster |
| Nemotron Streaming (English) | 25.7 s | **68.5–68.6 ms** | 552–555 ms | 88% faster |
| Nemotron 3.5 Streaming | 10.0 s | **90.5–94.3 ms** | 472–476 ms | 80% faster |
| Nemotron 3.5 Streaming | 25.7 s | **128–136 ms** | 1171–1184 ms | 89% faster |
| Qwen3-ASR 0.6B (int8, v4 graph) | 10.0 s | **120.7–128.1 ms** | 4-bit 126.7–136.0 / 6-bit 134.1–144.8 / 8-bit 159.2–173.8 ms | 5–6% faster than 4-bit (same round), faster than 6- and 8-bit |
| Qwen3-ASR 0.6B (int8, v4 graph) | 25.7 s | 232.7–243.3 ms | 4-bit 221.9–237.2 / 6-bit 245.0–262.6 / 8-bit 273.9–292.5 ms | **3–5% slower than 4-bit**, 5–7% faster than 6-bit, 11–15% faster than 8-bit |
| Qwen3-ASR 1.7B (int8, v4 graph) | 10.0 s | 280.0–284.4 ms | 4-bit 217.0–226.7 / 6-bit 273.4–284.4 / 8-bit 316.5–332.5 ms | **24–31% slower than 4-bit**, level with 6-bit (−2 to +2%), 10–16% faster than 8-bit |
| Qwen3-ASR 1.7B (int8, v4 graph) | 25.7 s | 497.2–497.7 ms | 4-bit 392.6–408.6 / 6-bit 489.2–521.3 / 8-bit 565.3–585.6 ms | **22–27% slower than 4-bit**, 2% slower to 5% faster than 6-bit, 12–15% faster than 8-bit |
| Canary-Qwen 2.5B | 10.0 s | **297–302 ms** | no MLX port | (previous palette4 asset: 3565–3670 ms) |
| Canary-Qwen 2.5B | 25.7 s | **481–516 ms** | no MLX port | (previous palette4 asset: 6356–6365 ms) |

Accuracy beside the Qwen3-ASR and Nemotron rows. Qwen3-ASR rows re-measured 2026-12-10 (seventh pass),
alternating A B A B over two rounds, with other apps holding the GPU at 80–98 % "Device Utilization"
before every batch (so absolute numbers run high on both sides). Qwen3-ASR parity = clips text-identical
to upstream `Qwen3ASRModel.transcribe` (fp32, CPU) on 49 FLEURS clips (22 English `en_us` test clips incl.
the two timing clips, `fixtures/sample.wav`, 26 in 13 languages):

| Model | Voixful int8 v4 (shipped) | previous int8 v3 | Voixful int4 GPTQ (not shipped) | MLX 4-bit | MLX 6-bit | MLX 8-bit |
|---|---|---|---|---|---|---|
| Qwen3-ASR 0.6B parity | **42/49** | 42/49 | 16/49 (99 / 202 ms) | 10/49 | 23/49 | 25/49 |
| Qwen3-ASR 1.7B parity | **45/49** | 44/49 | 26/49 (202–204 / 354–358 ms) | 18/49 | 33/49 | 33/49 |

(MLX and int4 parity from the sixth pass, on a 49-clip set that shares 48 clips with this one.)
The v4 graph keeps int8 weights and changes structure only: q/k RMSNorm + RoPE inside the
attention kernel, an exact two-stage lm_head argmax that reads half the head's bytes on most steps,
six encoder/prefill windows on the 0.6B, and (0.6B) one int8 scale per 64 input channels.
**MLX 4-bit is still faster on the 25.7 s clip (0.6B, by 3–5 %) and on both clips for the 1.7B
(by 22–31 %).** The decode loop is bound by weight bandwidth (1.7B: ~1.7 GB per token at ~225–245 GB/s
≈ 7 ms; MLX 4-bit reads ~0.97 GB, ~4.7 ms), so an int8 build cannot reach 4-bit speed, and no int4
placement passed the accuracy rule (convert/qwen3-asr README).
No MLX build reaches the int8 assets' accuracy. Nemotron word errors on 23 FLEURS English clips: 62 / 80 (English / 3.5)
against mlx-audio 62 / 81 and upstream NeMo fp32 62 / 80; the mlx-audio Nemotron timings are
`generate(path)` (file read + mel + streaming encode + decode), Voixful's `transcribe(audio:)` from
samples.

Canary-Qwen 2.5B has no MLX port (no mlx-community or mlx-audio build of the SALM model as of
2026-12-10; mlx-audio's `canary` is Canary-1B-v2), so its rows compare against the previously
published palette4 asset, measured alternately (A B A B) with other apps holding the GPU at 90–98 %.
Parity, text-identical to upstream NeMo `SALM.generate` (fp32, CPU, greedy) on 23 English clips (22
FLEURS incl. the two timing clips + `fixtures/sample.wav`): v2 **22/23**, palette4 1/23. Peak
footprint 2.4 GB (palette4 9–10 GB), cold load 1.6 s with a cached specialization (palette4 17 s).

Cohere Transcribe 2 runs at about 270x real time (Nano) and 130x (2B) on the 25.7 s
clip. MLX side: `CohereLabs/cohere-transcribe-2.0-nano` and
`CohereLabs/cohere-transcribe-2.0` through mlx-audio at bf16;
`mlx-community/parakeet-tdt-0.6b-v2` / `-v3` through parakeet-mlx 0.8.0 at bf16;
`mlx-community/whisper-large-v3-turbo-q4` through mlx-whisper 0.4.3 without
timestamps (its faster mode; 166 / 199 ms with them);
`mlx-community/whisper-base-mlx-4bit` / `whisper-base.en-mlx-4bit` / `whisper-small-mlx-4bit` /
`whisper-medium-mlx-4bit` / `whisper-large-v3-mlx-4bit` the same way (greedy, temperature 0; the
Small / Medium / Large v3 rows were measured alternately with MLX, A B A B). Parakeet and Whisper
rows measured 2026-12-09 with the v2 assets (`<id>-v2.aimodel`); the Whisper Base pair
decode in one in-graph while loop per pass (convert/whisper `--graph v3`), Small / Medium /
Large v3 the same loop with custom Metal attention kernels (`--graph v4`);
`ibm-granite/granite-speech-5.0-470m-turboctc` and `mlx-community/granite-speech-4.1-2b-nar-mlx`
through mlx-audio 0.6.10 at bf16 (the NAR's 5-bit build: 70.6 / 150.3 ms);
`ibm-granite/granite-speech-5.0-2b` through mlx-audio 0.6.10 at bf16 with `punctuate=True` (the
same instruction Voixful sends; the v2 asset decodes the whole pass in one in-graph while loop,
convert/granite-speech-5 `--graph v2`); `mlx-community/Qwen3-ASR-0.6B` / `-1.7B` 4-, 6- and 8-bit
builds through mlx-audio 0.6.10, against the Qwen3-ASR v2 assets (convert/qwen3-asr `--graph v4`: int8
LLM weights, right-sized prefill, the whole decode as one two-level in-graph loop with custom Metal
attention), measured alternately with MLX (A B A B), two rounds, ranges over the rounds. Clips:
FLEURS `en_us` test rows 110 (10.0 s) and 300 (25.7 s). Every shipped model is in the table except
the gated Cohere Transcribe (03-2026).


Assets must be exported with **coreai-torch ≥ 0.4.1** — 0.4.0-era exports fail
to load from macOS 27 beta 3 on ("Failed to convert to versioned IR").

Warm per-utterance numbers, M5 Pro, v2 assets on the GPU unless a row says otherwise; the clip is
the 5.5 s `fixtures/sample.wav` unless a row names another length:

| Backend | Wall (session-style) | Stage split | Notes |
|---|---|---|---|
| Nemotron (streaming, v2 asset) | 7–12 ms per chunk | one encoder dispatch per chunk (80 / 160 / 560 / 1120 ms tiers; 320 rounds up to 560 on the English model) + CPU RNN-T | live text identical to the batch pass at the same tier; the palette4 asset took 19–34 ms per chunk |
| Nemotron (batch, v2 asset, 25.7 s clip) | ~0.07 s (3.5: ~0.13 s) | NeMo mel 3 / first chunk + one 24-chunk encoder window ~35 / CPU RNN-T ~30 ms (3.5: ~100 ms, 13k vocab) | 1120 ms tier by default; `--chunk` picks another tier. mlx-audio on the same machine: 0.55 s / 1.18 s |
| Parakeet v2 (full-context, v2 asset, 25.7 s clip) | ~0.05 s | mel 5 / encode 26–34 / decode 21 ms | fp16 int8-b32 SDPA encoder; CPU transducer decode from `transducer.json/.bin` in the asset |
| Cohere Transcribe 03-2026 (AED, palette4 asset) | ~0.29 s | mel 1 / encode 127 / decode 160 ms | + ~1.1 s one-time encoder window load, hidden by `prepare()` prewarm in session use |
| Granite NAR 2B (v2 asset, 25.7 s clip) | ~0.13 s | encode 77 / edit 58 ms (mel in-graph) | best WER we ship (4.95); NO autoregressive loop — two dispatches per clip; `GRANITE_TRACE=1` |
| Granite TurboCTC 470M (v2 asset) | ~0.01–0.02 s | one dispatch (mel + encoder + CTC argmax in-graph): 10 ms @10 s, 21 ms @25.7 s | WER 5.00 at Parakeet size; cased + punctuated (palette4 asset: lowercase); `TURBOCTC_TRACE=1` |
| Granite Speech 5.0 2B (v2 asset, 25.7 s clip) | ~0.63 s | encode 79 / prefill + 50-token decode in ONE loop dispatch (10 s clip: 333 ms total; one loop function per asset since 2026-12-09) | punctuated multilingual SALM; GPU, fp16 int8-b32; 0.82 GB peak footprint (palette4: 1.5 s on 5.5 s, 63 ms/step); `GRANITE5_TRACE=1` |
| Canary-Qwen 2.5B (v2 asset) | ~0.3 / ~0.5 s (10 / 25.7 s) | encode 23–34 ms, prefill 30–49 ms, decode ~8.5 ms/token (one loop dispatch); `--bullets` adds ~0.35–0.45 s | best punctuation+casing; palette4 asset was 3.6 / 6.4 s; `CANARY_TRACE=1` |
| Qwen3-ASR 0.6B (v2 asset, 25.7 s clip) | ~0.24 s | mel 2 / encode 26 / prefill 21 + 56 tokens in ONE loop dispatch (~3.3 ms/step; 10 s clip: ~0.12 s) | multilingual; GPU; int8 LLM, v4 graph (parity 42/49 vs MLX 4/6/8-bit 10/23/25); 2.1 GB peak footprint; `QWEN3_TRACE=1` |
| Cohere Transcribe 2 Nano | ~0.045 s | v2 asset: mel 1 / encode 9 / 25 tokens × 1.4 ms (10 s clip: 54 ms total, encode 12; 25.7 s: 94 ms, encode 17 — mlx-audio bf16 on the same clips: 59 / 103 ms) | GPU; fast encoder (composite ops, int8 weights, 5–35 s windows) + `decoder.aimodel` (8 tokens per dispatch, prompt prefill); 0.82 GB peak footprint; published 0.5.0 asset: 93 / 157 ms; `COHERE2_TRACE=1` |
| Cohere Transcribe 2 (2B) | ~0.095 s | v2 asset: mel 1 / encode 33 / 25 tokens × 2.5 ms (10 s clip: 121 ms total, encode 46; 25.7 s: 196 ms, encode 74 — mlx-audio bf16: 126 / 229 ms) | as for Nano; 2.75 GB peak footprint (published 0.5.0 asset: 1.05 GB, 277 / 474 ms); WER 4.97 |
| Qwen3-ASR 1.7B (v2 asset, 25.7 s clip) | ~0.50 s | mel 2 / encode 31 / prefill 48 + 56 tokens in ONE loop dispatch (~7.6 ms/step; 10 s clip: ~0.28 s) | multilingual, 5.76 WER; GPU; int8 LLM, v4 graph (parity 45/49 vs MLX 4/6/8-bit 18/33/33); 2.2 GB peak footprint |

- **Multi-window encoders**: full-context runtimes pick the smallest exported window
  that fits the clip (for example Cohere Transcribe 2: 5/8/12/18/26/35 s; Qwen3-ASR 0.6B:
  12/16/20/24/27/30 s). Nemotron picks a chunk tier (80 / 160 / 560 / 1120 ms).
- **Prewarm**: `prepare()` background-loads likely inference functions so weight
  materialization overlaps audio capture (`VOIXFUL_PREWARM=0` disables;
  `VOIXFUL_SETTLE_MS=<ms>` emulates capture idle for CLI benchmarking).
- **Tracing**: `NEMOTRON_TRACE=1` / `PARAKEET_TRACE=1` / `COHERE_TRACE=1` / `COHERE2_TRACE=1` print
  per-utterance stage breakdowns to stderr.
- **Placement**: every model specializes for the **GPU** by default; nothing runs on
  the Neural Engine unless asked (on macOS 27.3 the ANE path aborts the process inside
  MPSGraph on the Cohere Transcribe 2 assets). `VOIXFUL_COMPUTE=gpu|ane|cpu` pins
  whole-model specialization, `VOIXFUL_COMPUTE=auto` restores Core AI's
  auto-partitioned placement (the unset default through 0.7.1, may use the ANE);
  `VOIXFUL_COMPUTE_DECODE=...` pins the decode-side second instance;
  `VOIXFUL_COHERE_DECODER_ASSET=<path>` sources Cohere decoder functions from the
  decoder-only companion asset. Measured on the old 0.x palette4 assets:
  the per-step decode cost (~4.6 ms/step Cohere 03-2026, ~0.5 ms/dispatch transducer)
  did not change with placement, kernel count, weight bandwidth or payload, so the
  default placement was already optimal. The v2 assets run on the GPU by default.

## Publishing models

- **Code → GitHub** (this repo).
- **Model weights → Hugging Face.** `.aimodel` files are large binaries, and Hugging Face
  is built for them. Each model has its own repo under
  [`AustinJiangH`](https://huggingface.co/AustinJiangH), named `voixful-<model id>`, holding
  the `.aimodel` contents and a model card. The registry in
  [`Sources/VoixfulEngine/Resources/models.json`](Sources/VoixfulEngine/Resources/models.json)
  records the repo and file name for each model.

## Contributing

Issues and pull requests are welcome. A good first contribution is **a new
backend**: add a `convert/<model>/` pipeline that emits a `.aimodel`, then a
matching `Voixful<Model>` target conforming to `Transcribing` — the analyzer only
knows the protocol, so nothing else changes. See [`CONTRIBUTING.md`](CONTRIBUTING.md)
for the build/test loop and the backend checklist.

## License (dual)

Two licenses, by artifact type:

- **Code in this repo → Apache License 2.0** — see [`LICENSE`](LICENSE) and
  [`NOTICE`](NOTICE).
- **Model weights** (each `.aimodel` and any quantized/palettized derivative) →
  **the license of the upstream checkpoint it derives from**, which differs per
  model. Retain the upstream attribution + license when you redistribute:

  | Backend | Upstream checkpoint | Weights license |
  |---|---|---|
  | Nemotron | `nvidia/nemotron-speech-streaming-en-0.6b` | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
  | Nemotron 3.5 ASR | `nvidia/nemotron-3.5-asr-streaming-0.6b` | [OpenMDW-1.1](https://openmdw.ai/license/1-1/) |
  | Parakeet v2/v3 | `nvidia/parakeet-tdt-0.6b-v2` / `-v3` | CC-BY-4.0 |
  | Cohere Transcribe | `CohereLabs/cohere-transcribe-03-2026` | upstream (gated — see `convert/cohere-transcribe/README.md`) |
  | Granite NAR | `ibm-granite/granite-speech-4.1-2b-nar` | Apache-2.0 |
  | Canary-Qwen | `nvidia/canary-qwen-2.5b` | CC-BY-4.0 |
  | Whisper | `openai/whisper-*` | MIT |
  | Qwen3-ASR | `Qwen/Qwen3-ASR-0.6B` / `-1.7B` | Apache-2.0 |
  | Granite Speech 5.0 | `ibm-granite/granite-speech-5.0-2b` | Apache-2.0 |
  | Cohere Transcribe 2 | `CohereLabs/cohere-transcribe-2.0-nano` / `-2.0` | Apache-2.0 |

  See [`MODEL_CARD.md`](MODEL_CARD.md) and the per-model `convert/*/README.md`.

The weights are **not** covered by this repo's Apache license; keep the two
clearly separated when you redistribute.
