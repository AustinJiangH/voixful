# Voixful model registry (`models.json`)

A machine-readable catalog of every shipping model + its metadata. It is **data,
not Swift** — bundled as a SwiftPM resource so any app depending on the package
can list/download models via `ModelRegistry.bundled` (see
`Sources/VoixfulEngine/Shared/ModelRegistry.swift`). Edit this JSON to change the
catalog; nothing is hard-coded.

## Top level

| Field | Meaning |
|---|---|
| `schemaVersion` | Integer; bump on breaking schema changes. |
| `downloadDir` | Default install directory for downloaded `.aimodel`s: `~/.cache/voixful/models`, one `<id>-v2.aimodel` folder per model. `~` expands to the user's home (`ModelRegistry.downloadDirURL`). |
| `scoring` | The documented `accuracy` / `speed` bucketing (below), embedded so it travels with the data. |
| `models` | Array of model entries. |

## Per-model schema

`id` (stable slug) · `displayName` · `backend` (must equal a `ModelBackend`
rawValue: `nemotron` \| `parakeet` \| `cohere` \| `granite` \| `canary` \|
`whisper` \| `qwen3` \| `turboctc` \| `granite5` \| `cohere2`) · `architecture` · `upstreamRepo` (attribution) · `releaseDate` (`YYYY-MM-DD`, the day the upstream model was first published — the creation date of `upstreamRepo` on Hugging Face; exposed as `releaseDateValue: Date?`) · `streaming` (bool) ·
`languages` (BCP-47 codes) · `params` (e.g. `"0.6B"`) · `convertedSizeMB` (int,
the shipped `.aimodel` size on disk — the `<id>-v2.aimodel` build, or palette4 for the gated Cohere Transcribe 03-2026) · `singlePassWindowSeconds` (number, or
`null` for a native-streaming backend) · `accuracy` (0–10 int) · `speed` (0–10
int) · `shortDescription` · `wer` (number or `null`, Open ASR Leaderboard mean) ·
`license` (SPDX-ish) · `excludeFromDownloads` (bool) · optional
`isDefaultDownload` (bool) · optional `notes` (estimate/caveat) · `download`
(`source` = `"huggingface"`, `repo`, `revision`, `assetName`).

Invariant: `singlePassWindowSeconds` is `null` **iff** `streaming` is `true`
(only Nemotron streams natively; every full-context backend has a window). The
window value is sourced from `ModelBackend.singlePassWindowSeconds`.

## Scoring — `accuracy` and `speed` (0–10)

Both scores are **derived from documented buckets**, not hand-picked, so they are
reproducible. The buckets are also embedded under the top-level `scoring` key.

### `accuracy` — bucketed from Open ASR Leaderboard mean WER (lower WER → higher)

| WER (mean, ≤) | accuracy |
|---|---|
| 5.0 | 9 |
| 5.5 | 8 |
| 6.0 | 7 |
| 7.0 | 6 |
| 8.0 | 5 |
| 10.0 | 4 |
| (worse / unknown) | 3 |

Applied: granite 4.95 → 9 · canary 5.06 → 8 · granite-speech-5.0-2b 5.06 → 8 · cohere 5.20 → 8 · parakeet-v2
5.39 → 8 · parakeet-v3 5.66 → 7 · nemotron 5.73 → 7 · whisper-large-v3 7.44 → 5 ·
whisper-large-v3-turbo 7.83 → 5 · whisper-medium 8.6 → 4 · whisper-small
9.8 → 4 · whisper-base.en 10.33 → 3 · whisper-base 12.8 → 3 · qwen3-asr-1.7b 5.76 → 7 ·
cohere-transcribe-2.0 4.97 → 9 · cohere-transcribe-2.0-nano 5.77 → 7 (Open ASR
Leaderboard v1.18 9-set means from the model cards) ·
nemotron-3.5 / qwen3-asr-0.6b (not on the leaderboard → unknown) → 3.

### `speed` — bucketed from native-streaming vs. full-context single-pass latency

Latencies are warm single-pass numbers measured on M5 Pro (README "Performance",
mainly the "Speed against MLX" table; the 25.7 s clip where both clips were timed).

| Condition | speed |
|---|---|
| native streaming (partials while you speak) | 10 |
| full-context pass ≤ 0.1 s | 9 |
| ≤ 0.5 s | 7 |
| ≤ 1.5 s | 5 |
| ≤ 3.0 s | 3 |
| slower | 2 |

Applied: nemotron / nemotron-3.5 (streaming) → 10 · parakeet v2/v3 (v2 assets: ~0.05 / ~0.07 s on
25.7 s) → 9 · granite-speech-5.0-470m-turboctc (v2 asset: ~0.02 s on 25.7 s) → 9 · granite NAR (v2
asset: ~0.13 s on 25.7 s) → 7 · cohere 03-2026 (palette4 asset: ~0.29 s on the 5.5 s clip) → 7 · whisper-base / whisper-base.en (v2 assets: ~0.04 s on the 25.7 s clip) → 9 · whisper-small (v2 asset: ~0.09 s on the
25.7 s clip) → 9 · whisper-large-v3-turbo (v2 asset: ~0.16 s on 25.7 s) → 7 · whisper-medium (v2 asset: ~0.23 s on 25.7 s) → 7 ·
whisper-large-v3 (v2 asset: ~0.41 s on 25.7 s) → 7 ·
granite-speech-5.0-2b (v2 asset: ~0.63 s on the 25.7 s clip, 0.33 s on 10 s; one in-graph decode loop per pass) → 5 ·
qwen3-asr-0.6b (v2 asset, int8 v4 graph: ~0.24 s on the 25.7 s clip, one decode loop function) → 7 · qwen3-asr-1.7b (v2 asset, int8 v4 graph: ~0.50 s on 25.7 s) → 7 ·
cohere-transcribe-2.0-nano / cohere-transcribe-2.0 → 7 (scored on the first 0.5.0 builds, ~0.22 / ~0.41 s;
the v2 assets take ~0.094 / ~0.19 s on 25.7 s, which would put Nano at 9; its score has not been updated) ·
canary-qwen-2.5b (v2 asset: 0.48–0.52 s on the 25.7 s clip under 90–98 % GPU load from other apps, on the 0.5 s edge; one decode loop function for both passes) → 5.

## Estimated vs. measured

`convertedSizeMB` is **measured** (`du -sm` of the shipped `<id>-v2.aimodel`).
The gated Cohere Transcribe 03-2026 is the exception: its size is of a locally
built palette4 asset (not published). `wer`
values are Open ASR Leaderboard means; the Whisper figures are the published
English WERs for each checkpoint.
