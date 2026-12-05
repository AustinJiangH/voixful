// Detect which decode runtime an `.aimodel` needs, from its function signatures.
//
// The right backend is a property of the asset, so the CLI shouldn't have to be
// told. We read it straight from the on-disk asset summary — NOT by specializing
// a runnable model (that would share a cached instance with the engine and
// corrupt the streaming encoder's state setup):
//
//   - Granite Speech 5 (SALM): has a `step_granite5` function (autoregressive
//     Granite LLM decode, IBM). Distinct from `step_asr`/`step_qwen3`, and it
//     ships no `edit_`/`ctc_`/`decode_` functions, so no other rule claims it.
//   - Qwen3-ASR (SALM): has a `step_qwen3` function (autoregressive Qwen3 decode,
//     Alibaba/Qwen). Distinct entrypoint name keeps it apart from Canary's `step_asr`.
//   - Canary-Qwen (SALM): has a `step_asr` function (autoregressive Qwen3 decode).
//   - Granite (NAR): has `edit_<A>_<U>` single-pass LLM edit functions.
//   - Granite TurboCTC: has `ctc_<F>` functions (encoder + CTC head + argmax in
//     one graph; no decoder at all).
//   - Whisper (attention encoder-decoder): has a `whisper_decode` function (the
//     distinctive name keeps it apart from Cohere's `decode_step*`).
//   - Cohere (attention encoder-decoder): has a `decode_step*` function.
//   - Nemotron (streaming, cache-aware RNN-T): `encode` carries streaming cache
//     STATES (cache_last_channel/…), no `decode_step`.
//   - Parakeet (full-context TDT): `encode` has no states.

import CoreAI
import Foundation

public enum ModelBackend: String, Sendable, CaseIterable {
    case nemotron, parakeet, cohere, granite, canary, whisper, qwen3, turboctc, granite5

    /// Longest audio the backend's standard converted asset transcribes in ONE
    /// pass — the SMALLER of its fixed encoder window and any downstream decoder
    /// token cap (the same quantity each engine exposes at runtime as
    /// `maxAudioSamples`, here as static registry metadata / 16 kHz seconds):
    ///   • parakeet — 30 s (3000-frame mel encoder window; asset carries the exact
    ///                value in parakeet.json — older 1000-frame assets are 10 s)
    ///   • cohere   — 15 s (108-token AED decoder cap binds before the 35 s window)
    ///   • granite  — 32 s (largest 1600-frame encoder window; token budget scales)
    ///   • turboctc — 30 s (largest 1536-frame window ≈ 30.7 s; turboctc.json
    ///                carries the exact table)
    ///   • canary   — 36 s (256-token decode cap binds before the 40 s window)
    ///   • qwen3    — 30 s (audio tower's fixed 30 s Whisper window / 3000 mel
    ///                frames; converted asset ships a single encode_3000)
    ///   • granite5 — 36 s (largest 1800-frame encoder window; granite5.json
    ///                carries the exact table — the 360-token decode cap holds
    ///                a dense 36 s transcript)
    ///   • whisper  — 30 s (Whisper's fixed 30 s encoder window; audio is always
    ///                padded/truncated to it)
    ///   • nemotron — nil  (cache-aware streaming; no window, unbounded)
    ///
    /// This is NOT a limit on what a user may dictate: the full-context
    /// transcribers segment longer audio automatically (see VoixfulFullContext
    /// `LongForm`). It's an informational hint for consumers — e.g. a live HUD
    /// showing where a single re-transcribe pass tops out.
    public var singlePassWindowSeconds: Double? {
        switch self {
        case .nemotron: return nil
        case .parakeet: return 30
        case .cohere:   return 15
        case .granite:  return 32
        case .turboctc: return 30
        case .canary:   return 36
        case .qwen3:    return 30
        case .whisper:  return 30
        case .granite5: return 36
        }
    }
}

extension ModelBackend {
    /// The function names + their state names, read from the on-disk asset
    /// summary (metadata only — no specialization).
    public struct AssetFunctions: Sendable {
        public let names: Set<String>
        /// Whether `encode` carries cache states (streaming, cache-aware).
        public let encodeHasStates: Bool
    }

    public static func assetFunctions(modelURL: URL) throws -> AssetFunctions {
        let asset = try AIModelAsset(contentsOf: modelURL)
        guard let summary = try asset.summary(includingStatistics: false) else {
            throw ASRError.modelLoadFailed("no asset summary for \(modelURL.path)")
        }
        let names = Set(summary.functions.map { $0.name })
        let encodeHasStates = summary.functions
            .first(where: { $0.name == "encode" })
            .map { !$0.states.isEmpty } ?? false
        return AssetFunctions(names: names, encodeHasStates: encodeHasStates)
    }

    /// The single backend-classification rule, over already-read functions. Both
    /// `detect` and the CLI go through this so the heuristic lives in one place.
    /// Cohere is any AED decode entrypoint: lean assets ship only the cached
    /// decoders (decode_x4/decode_step_fused); `decode_step` is the legacy
    /// stateless program, exported only under `--legacy-decoders`.
    public static func classify(_ fns: AssetFunctions) -> ModelBackend {
        // Granite Speech 5 SALM (IBM): AR Granite step function. Exact-name match
        // on a name no other backend uses; its other functions (encode_<F>,
        // embed_<N>, prefill_g5_<L>) carry no `edit_`/`ctc_`/`decode_` prefix and
        // are stateless, so it must be claimed before the Parakeet fallback.
        if fns.names.contains("step_granite5") {
            return .granite5
        }
        // Qwen3-ASR SALM (Alibaba/Qwen): AR Qwen3 step function. Distinct
        // entrypoint (`step_qwen3`) so it isn't confused with Canary's `step_asr`;
        // like Canary its encode_<T> functions are stateless (would else fall
        // through to Parakeet), so it's checked up here before the fallbacks.
        if fns.names.contains("step_qwen3") {
            return .qwen3
        }
        // Canary-Qwen SALM: AR Qwen3 step functions. Checked first — its
        // encode_<T> functions are stateless like Parakeet's.
        if fns.names.contains("step_asr") {
            return .canary
        }
        // Granite NAR: single-pass LLM edit entrypoints (edit_<A>_<U>).
        if fns.names.contains(where: { $0.hasPrefix("edit_") }) {
            return .granite
        }
        // Granite TurboCTC: pure-CTC window functions (ctc_<F>). No decoder
        // entrypoint at all, so nothing below would claim it anyway.
        if fns.names.contains(where: { $0.hasPrefix("ctc_") }) {
            return .turboctc
        }
        // Whisper AED: distinctively-named decode entrypoint. Checked BEFORE
        // Cohere so the generic `decode_*` rule below can't shadow it.
        if fns.names.contains("whisper_decode") {
            return .whisper
        }
        if !fns.names.isDisjoint(with: ["decode_x4", "decode_step_fused", "decode_step_cached", "decode_step"]) {
            return .cohere
        }
        if fns.encodeHasStates { return .nemotron }   // cache-aware streaming encoder
        return .parakeet
    }

    /// Classify the asset by its function signatures (reads metadata only).
    /// Throws `NotATranscriptionModelError` for a text-to-speech asset (see
    /// `SynthesisBackend`) instead of letting it fall through to Parakeet.
    public static func detect(modelURL: URL) throws -> ModelBackend {
        let fns = try assetFunctions(modelURL: modelURL)
        try requireTranscription(fns, modelURL: modelURL)
        return classify(fns)
    }

    /// Throws `NotATranscriptionModelError` when the functions belong to a TTS asset.
    public static func requireTranscription(_ fns: AssetFunctions, modelURL: URL) throws {
        if let tts = SynthesisBackend.classify(fns.names) {
            throw NotATranscriptionModelError(modelURL: modelURL, synthesisBackend: tts)
        }
    }
}

/// Raised by `ModelBackend.detect` for an asset that is a text-to-speech model.
public struct NotATranscriptionModelError: Error, CustomStringConvertible, Sendable {
    public let modelURL: URL
    public let synthesisBackend: SynthesisBackend

    public var description: String {
        "\(modelURL.lastPathComponent) is a text-to-speech model (\(synthesisBackend.rawValue)), not a "
            + "transcription model — use `voixful speak` / `SynthesisRegistry` instead"
    }
}
