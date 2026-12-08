// VoixfulSpeech — choosing the spoken language.
//
// Every transcriber takes a `Locale`. A concrete locale (`de-DE`, `ja-JP`, …)
// tells a backend that can be prompted with a language (Nemotron 3.5,
// Cohere Transcribe 2) which one to expect. `Locale.autoDetect` asks it to
// detect the language itself instead — on Cohere Transcribe 2 that also lets
// the model switch languages within one utterance (code-switching). Backends
// without language prompting ignore the locale.
//
// This names the convention the CLI already uses (`--language auto`):
// `Locale(identifier: "auto")`, with the BCP-47 "undetermined" / "multiple"
// codes `und` / `mul` accepted as aliases.

import Foundation

extension Locale {
    /// Detect the spoken language (per utterance / per long-form chunk) rather
    /// than assume one. Same as `Locale(identifier: "auto")`.
    public static let autoDetect = Locale(identifier: "auto")

    /// Locale identifiers that request language auto-detection.
    public static let autoDetectIdentifiers: Set<String> = ["auto", "und", "mul"]

    /// Whether this locale requests language auto-detection.
    public var isAutoDetect: Bool { Self.autoDetectIdentifiers.contains(identifier.lowercased()) }
}
