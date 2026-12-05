// VoixfulGraniteSpeech5 — IBM **Granite Speech 5.0 2B** (SALM: conformer encoder +
// Q-Former projector + Granite LLM decoder) as a `Transcribing` backend behind
// the Voixful façade. Full-context; lifecycle via the shared
// `FullContextTranscriber`. Multilingual ASR (en, fr, de, es, pt, ja) with
// punctuation and capitalization; the language is auto-detected from the audio,
// so every locale runs the same prompt and graph.

import Foundation
import VoixfulEngine
import VoixfulFullContext

extension Granite5Engine: FullContextEngine {
    public static let displayName = "Granite Speech 5.0"
    public static let identifierSuffix = "granite5"
    public static let supportedLocales = [
        Locale(identifier: "en-US"), Locale(identifier: "fr-FR"), Locale(identifier: "de-DE"),
        Locale(identifier: "es-ES"), Locale(identifier: "pt-BR"), Locale(identifier: "ja-JP"),
    ]
}

public typealias Granite5Transcriber = FullContextTranscriber<Granite5Engine>
