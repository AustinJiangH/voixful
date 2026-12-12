#!/usr/bin/env bash
# Verify the voixful CLI end-to-end across the model architectures whose assets
# are present (Nemotron streaming RNN-T, Parakeet full-context TDT, Cohere AED,
# Granite NAR, Canary-Qwen and Qwen3-ASR SALM, Whisper, Cohere Transcribe 2).
#
# Usage:
#   scripts/verify-backends.sh [MODELS_DIR]
#
# MODELS_DIR (default: ~/.cache/voixful/models) holds the assets: the shipped
# <id>-v2.aimodel builds and, where still kept, the older 0.x palette4 builds. Each is
# self-contained (pieces.txt bundled inside the .aimodel dir). Any backend whose
# asset is missing is SKIPPED (not failed), so a partial model set still passes:
#   nemotron-speech-streaming-en-0.6b-palette4.aimodel
#   nemotron-3.5-asr-streaming-0.6b-palette4.aimodel   (multilingual; en-US + auto)
#   nemotron-speech-streaming-en-0.6b-v2.aimodel / nemotron-3.5-asr-streaming-0.6b-v2.aimodel
#   parakeet-tdt-0.6b-v3-palette4.aimodel / parakeet-tdt-0.6b-v2-v2.aimodel / parakeet-tdt-0.6b-v3-v2.aimodel
#   cohere-transcribe-03-2026-palette4.aimodel
#   granite-speech-4.1-2b-nar-palette4.aimodel / granite-speech-4.1-2b-nar-v2.aimodel
#   granite-speech-5.0-470m-turboctc-palette4.aimodel / granite-speech-5.0-470m-turboctc-v2.aimodel
#   canary-qwen-2.5b-palette4.aimodel / canary-qwen-2.5b-v2.aimodel
#   whisper-base-palette4.aimodel / whisper-large-v3-turbo-v2.aimodel / whisper-base-v2.aimodel / whisper-base.en-v2.aimodel
#   whisper-small-v2.aimodel / whisper-medium-v2.aimodel / whisper-large-v3-v2.aimodel
#   qwen3-asr-0.6b-palette4.aimodel / qwen3-asr-0.6b-v2.aimodel
#   qwen3-asr-1.7b-palette4.aimodel / qwen3-asr-1.7b-v2.aimodel
#   granite-speech-5.0-2b-palette4.aimodel / granite-speech-5.0-2b-v2.aimodel
#   cohere-transcribe-2.0-nano-v2.aimodel / cohere-transcribe-2.0-v2.aimodel
#     (Cohere Transcribe 2 v2: int8 fast encoder + fp16 decoder companion + timestamp heads)
#
# Builds release if needed, runs each present backend on fixtures/sample.wav, and
# checks the transcript. Exits non-zero on any failure.

set -uo pipefail
cd "$(dirname "$0")/.."

Q="${1:-$HOME/.cache/voixful/models}"
NEMOTRON="nemotron-speech-streaming-en-0.6b-palette4.aimodel"
NEMOTRON35="nemotron-3.5-asr-streaming-0.6b-palette4.aimodel"
PARAKEET="parakeet-tdt-0.6b-v3-palette4.aimodel"
COHERE="cohere-transcribe-03-2026-palette4.aimodel"
GRANITE="granite-speech-4.1-2b-nar-palette4.aimodel"
TURBOCTC="granite-speech-5.0-470m-turboctc-palette4.aimodel"
CANARY="canary-qwen-2.5b-palette4.aimodel"
CANARY_V2="canary-qwen-2.5b-v2.aimodel"
WHISPER="whisper-base-palette4.aimodel"
PARAKEET2_V2="parakeet-tdt-0.6b-v2-v2.aimodel"
PARAKEET3_V2="parakeet-tdt-0.6b-v3-v2.aimodel"
WHISPER_TURBO_V2="whisper-large-v3-turbo-v2.aimodel"
WHISPER_BASE_V2="whisper-base-v2.aimodel"
TURBOCTC_V2="granite-speech-5.0-470m-turboctc-v2.aimodel"
GRANITE_V2="granite-speech-4.1-2b-nar-v2.aimodel"
WHISPER_BASE_EN_V2="whisper-base.en-v2.aimodel"
WHISPER_SMALL_V2="whisper-small-v2.aimodel"
WHISPER_MEDIUM_V2="whisper-medium-v2.aimodel"
WHISPER_LARGE_V3_V2="whisper-large-v3-v2.aimodel"
NEMOTRON_V2="nemotron-speech-streaming-en-0.6b-v2.aimodel"
NEMOTRON35_V2="nemotron-3.5-asr-streaming-0.6b-v2.aimodel"
QWEN3_06="qwen3-asr-0.6b-palette4.aimodel"
QWEN3_17="qwen3-asr-1.7b-palette4.aimodel"
QWEN3_06_V2="qwen3-asr-0.6b-v2.aimodel"
QWEN3_17_V2="qwen3-asr-1.7b-v2.aimodel"
GRANITE5="granite-speech-5.0-2b-palette4.aimodel"
GRANITE5_V2="granite-speech-5.0-2b-v2.aimodel"
COHERE2_NANO="cohere-transcribe-2.0-nano-v2.aimodel"
COHERE2="cohere-transcribe-2.0-v2.aimodel"
WAV="fixtures/sample.wav"
BIN=".build/release/voixful"

[ -x "$BIN" ] || { echo "building release…"; swift build -c release >/dev/null || exit 1; }

pass=0; fail=0; skip=0
check() {  # name, output, expected-substring (case-insensitive)
  if printf '%s' "$2" | grep -qi "$3"; then
    echo "  ✅ $1"; pass=$((pass+1))
  else
    echo "  ❌ $1 → '$(printf '%s' "$2" | head -1)'"; fail=$((fail+1))
  fi
}
run() {  # name, asset, expected-substring, [extra CLI args...]
  local name="$1" asset="$2" expect="$3"; shift 3
  if [ ! -e "$Q/$asset" ]; then
    echo "  ⏭️  $name (asset $asset not found)"; skip=$((skip+1)); return
  fi
  check "$name" "$($BIN transcribe "$WAV" --model "$Q/$asset" "$@" 2>&1)" "$expect"
}

echo "voixful backend verification (models: $Q)"

check "languages" "$($BIN languages 2>&1 | tr '\n' ' ')" "en-US"
run "nemotron streaming" "$NEMOTRON" "fox"
run "nemotron json"      "$NEMOTRON" "text" --format json
run "nemotron 3.5 en-US" "$NEMOTRON35" "fox" --language en-US
run "nemotron 3.5 auto"  "$NEMOTRON35" "fox" --language auto
run "nemotron (v2 asset)" "$NEMOTRON_V2" "the quick brown fox"
run "nemotron (v2 asset, 160 ms)" "$NEMOTRON_V2" "quick brown fox" --chunk 160
run "nemotron 3.5 en-US (v2 asset)" "$NEMOTRON35_V2" "the quick brown fox" --language en-US
run "nemotron 3.5 auto (v2 asset)" "$NEMOTRON35_V2" "quick brown fox" --language auto
run "parakeet"           "$PARAKEET" "quick brown fox"
run "cohere"             "$COHERE"   "quick brown fox"
run "granite"            "$GRANITE"  "quick brown fox"
run "turboctc"           "$TURBOCTC" "quick brown fox"
run "canary-qwen"        "$CANARY"   "quick brown fox"
run "canary-qwen (v2 asset)" "$CANARY_V2" "quick brown fox"
run "canary-qwen bullets (v2 asset)" "$CANARY_V2" "^- " --bullets
run "whisper"            "$WHISPER"  "quick brown fox"
run "parakeet v2 (v2 asset)" "$PARAKEET2_V2" "quick brown fox"
run "parakeet v3 (v2 asset)" "$PARAKEET3_V2" "quick brown fox"
run "whisper turbo (v2 asset)" "$WHISPER_TURBO_V2" "quick brown fox"
run "whisper base (v2 asset)" "$WHISPER_BASE_V2" "quick brown fox"
run "turboctc (v2 asset)" "$TURBOCTC_V2" "quick brown fox"
run "granite nar (v2 asset)" "$GRANITE_V2" "quick brown fox"
run "whisper base.en (v2 asset)" "$WHISPER_BASE_EN_V2" "quick brown fox"
run "whisper small (v2 asset)" "$WHISPER_SMALL_V2" "quick brown fox"
run "whisper medium (v2 asset)" "$WHISPER_MEDIUM_V2" "quick brown fox"
run "whisper large-v3 (v2 asset)" "$WHISPER_LARGE_V3_V2" "quick brown fox"
run "qwen3-asr 0.6b"     "$QWEN3_06" "test of the speech recognition"
run "qwen3-asr 1.7b"     "$QWEN3_17" "test of the speech recognition"
run "qwen3-asr 0.6b (v2 asset)" "$QWEN3_06_V2" "test of the speech recognition"
run "qwen3-asr 1.7b (v2 asset)" "$QWEN3_17_V2" "test of the speech recognition"
run "granite-speech-5"   "$GRANITE5" "quick brown fox"
run "granite-speech-5 (v2 asset)" "$GRANITE5_V2" "quick brown fox"
run "cohere2 nano en-US"  "$COHERE2_NANO" "test of the speech recognition"
run "cohere2 nano auto"   "$COHERE2_NANO" "quick brown fox" --language auto
run "cohere2 2.0 en-US"   "$COHERE2" "test of the speech recognition"
run "cohere2 2.0 auto"    "$COHERE2" "quick brown fox" --language auto

echo ""
echo "TOTAL: $pass passed, $fail failed, $skip skipped"
echo "(live mic TUI: 'voixful mic --model <$NEMOTRON>' — test manually)"
[ "$fail" -eq 0 ]
