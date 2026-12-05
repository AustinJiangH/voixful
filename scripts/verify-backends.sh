#!/usr/bin/env bash
# Verify the voixful CLI end-to-end across the model architectures whose assets
# are present (Nemotron streaming RNN-T, Parakeet full-context TDT, Cohere AED,
# Granite NAR, Canary-Qwen and Qwen3-ASR SALM, Whisper).
#
# Usage:
#   scripts/verify-backends.sh [MODELS_DIR]
#
# MODELS_DIR (default: ~/repos/voixful-models) holds the palette4 assets, each
# self-contained (pieces.txt bundled inside the .aimodel dir). Any backend whose
# asset is missing is SKIPPED (not failed), so a partial model set still passes:
#   nemotron-speech-streaming-en-0.6b-palette4.aimodel
#   nemotron-3.5-asr-streaming-0.6b-palette4.aimodel   (multilingual; en-US + auto)
#   parakeet-tdt-0.6b-v3-palette4.aimodel
#   cohere-transcribe-03-2026-palette4.aimodel
#   granite-speech-4.1-2b-nar-palette4.aimodel
#   granite-speech-5.0-470m-turboctc-palette4.aimodel
#   canary-qwen-2.5b-palette4.aimodel
#   whisper-base-palette4.aimodel
#   qwen3-asr-0.6b-palette4.aimodel
#   qwen3-asr-1.7b-palette4.aimodel
#   granite-speech-5.0-2b-palette4.aimodel
#
# Builds release if needed, runs each present backend on fixtures/sample.wav, and
# checks the transcript. With the ZONOS3 TTS asset (+ the Qwen3-ASR 0.6B asset for
# round trips) also checks speak/voices, a 6-sentence paragraph and the "Yes."
# length bound (needs python3 for WAV durations). Exits non-zero on any failure.

set -uo pipefail
cd "$(dirname "$0")/.."

Q="${1:-$HOME/repos/voixful-models}"
NEMOTRON="nemotron-speech-streaming-en-0.6b-palette4.aimodel"
NEMOTRON35="nemotron-3.5-asr-streaming-0.6b-palette4.aimodel"
PARAKEET="parakeet-tdt-0.6b-v3-palette4.aimodel"
COHERE="cohere-transcribe-03-2026-palette4.aimodel"
GRANITE="granite-speech-4.1-2b-nar-palette4.aimodel"
TURBOCTC="granite-speech-5.0-470m-turboctc-palette4.aimodel"
CANARY="canary-qwen-2.5b-palette4.aimodel"
WHISPER="whisper-base-palette4.aimodel"
QWEN3_06="qwen3-asr-0.6b-palette4.aimodel"
QWEN3_17="qwen3-asr-1.7b-palette4.aimodel"
GRANITE5="granite-speech-5.0-2b-palette4.aimodel"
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
run "parakeet"           "$PARAKEET" "quick brown fox"
run "cohere"             "$COHERE"   "quick brown fox"
run "granite"            "$GRANITE"  "quick brown fox"
run "turboctc"           "$TURBOCTC" "quick brown fox"
run "canary-qwen"        "$CANARY"   "quick brown fox"
run "whisper"            "$WHISPER"  "quick brown fox"
run "qwen3-asr 0.6b"     "$QWEN3_06" "test of the speech recognition"
run "qwen3-asr 1.7b"     "$QWEN3_17" "test of the speech recognition"
run "granite-speech-5"   "$GRANITE5" "quick brown fox"

# Text-to-speech: speak -> transcribe round trip (needs a STT asset too).
wav_seconds() { python3 -c "import sys, wave; w = wave.open(sys.argv[1]); print(round(w.getnframes() / w.getframerate(), 2))" "$1" 2>/dev/null || echo 0; }
ZONOS3="${ZONOS3_ASSET:-$Q/2026-12/tts/zonos3-mini-e6m8-fp16-r3.aimodel}"
STT_RT="${STT_ASSET:-$Q/2026-12/qwen3-asr-0.6b-palette4.aimodel}"
if [ -e "$ZONOS3" ] && [ -e "$STT_RT" ]; then
  check "zonos3 voices" "$($BIN voices --model "$ZONOS3" 2>&1 | tr '\n' ' ')" "Wyatt"
  TTS_WAV="$(mktemp -t zonos3).wav"
  "$BIN" speak "The quick brown fox jumps over the lazy dog." --model "$ZONOS3" --voice Wyatt --seed 11 \
    --output "$TTS_WAV" >/dev/null 2>&1
  check "zonos3 speak (en round trip)" "$($BIN transcribe "$TTS_WAV" --model "$STT_RT" 2>&1)" "quick brown fox jumps"
  "$BIN" speak "Wir fahren am Wochenende mit dem Zug nach Berlin." --model "$ZONOS3" --voice Liesel --seed 11 \
    --output "$TTS_WAV" >/dev/null 2>&1
  check "zonos3 speak (de round trip)" "$($BIN transcribe "$TTS_WAV" --model "$STT_RT" 2>&1)" "Zug nach Berlin"
  # Paragraph: one generation per sentence -> every sentence must be spoken (no invented / dropped ones).
  # Qwen3-ASR 0.6B garbles dense ~30 s files, so the WAV is cut at its pauses and transcribed piece by piece.
  PARA="The library opens at nine in the morning. Most visitors come for the newspapers and the quiet reading room. On Tuesdays, a volunteer teaches children how to build simple robots. The cafe on the ground floor sells soup and fresh bread. Last year the roof was repaired after a long winter storm. Everyone agrees that the building is the heart of the town."
  PARA_DIR="$(mktemp -d -t zonos3para)"
  "$BIN" speak "$PARA" --model "$ZONOS3" --voice Wyatt --seed 4 --output "$PARA_DIR/para.wav" >/dev/null 2>&1
  PARA_DUR="$(wav_seconds "$PARA_DIR/para.wav")"
  check "zonos3 paragraph duration (${PARA_DUR}s, 6 sentences)" \
    "$(python3 -c "import sys; d=float(sys.argv[1]); print('ok' if 18 <= d <= 45 else 'out of range')" "$PARA_DUR")" "^ok"
  python3 - "$PARA_DIR/para.wav" "$PARA_DIR" <<'PY'
import array, math, sys, wave
w = wave.open(sys.argv[1]); sr = w.getframerate(); a = array.array('h', w.readframes(w.getnframes()))
win = sr // 100; quiet = []
for i in range(0, len(a), win):
    s = a[i:i + win]; quiet.append(math.sqrt(sum(x * x for x in s) / max(1, len(s))) / 32768 < 10 ** (-50 / 20))
cuts, run = [0], 0
for i, q in enumerate(quiet):
    if q: run += 1
    else:
        if run >= 30 and i - run > 0: cuts.append((i - run // 2) * win)
        run = 0
cuts.append(len(a))
for k in range(len(cuts) - 1):
    o = wave.open(f"{sys.argv[2]}/piece{k:02d}.wav", "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(sr)
    o.writeframes(a[cuts[k]:cuts[k + 1]].tobytes()); o.close()
PY
  PARA_TEXT=""
  for piece in "$PARA_DIR"/piece*.wav; do
    PARA_TEXT="$PARA_TEXT $("$BIN" transcribe "$piece" --model "$STT_RT" 2>/dev/null | tr '\n' ' ')"
  done
  for k in "library opens" "newspapers" "simple robots" "soup" "roof was repaired" "heart of the town"; do
    check "zonos3 paragraph says '$k'" "$PARA_TEXT" "$k"
  done
  rm -rf "$PARA_DIR"
  # A very short text alone is length-capped (no seconds of invented words): "Yes." under 2.5 s, 3 seeds.
  for s in 1 2 3; do
    "$BIN" speak "Yes." --model "$ZONOS3" --voice Wyatt --seed $s --output "$TTS_WAV" >/dev/null 2>&1
    YES_DUR="$(wav_seconds "$TTS_WAV")"
    check "zonos3 'Yes.' seed $s is short (${YES_DUR}s)" \
      "$(python3 -c "import sys; d=float(sys.argv[1]); print('ok' if 0.2 <= d < 2.5 else 'too long')" "$YES_DUR")" "^ok"
  done
  rm -f "$TTS_WAV"
  check "stt refuses tts asset" "$($BIN transcribe "$WAV" --model "$ZONOS3" 2>&1)" "text-to-speech"
else
  echo "  ⏭️  zonos3 tts round trip (asset $ZONOS3 or $STT_RT not found)"; skip=$((skip+1))
fi

echo ""
echo "TOTAL: $pass passed, $fail failed, $skip skipped"
echo "(live mic TUI: 'voixful mic --model <$NEMOTRON>' — test manually)"
[ "$fail" -eq 0 ]
