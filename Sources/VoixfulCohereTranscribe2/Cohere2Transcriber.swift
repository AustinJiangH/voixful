// VoixfulCohereTranscribe2 — Cohere **Transcribe 2** (Nano 450M and 2.0 2B;
// `cohere_asr_v2` attention encoder-decoder) as a `Transcribing` backend behind
// the Voixful façade. Full-context; lifecycle via the shared
// `FullContextTranscriber` (live mic via `LiveFullContextTranscriber`). Both
// checkpoints share this one backend/runtime and differ only in the converted
// asset (dimensions come from the bundled cohere2.json).
//
// 14 languages. The transcriber's locale picks the decoder prompt's language
// token; `auto`/`und`/`mul` (or a locale outside the 14) lets the model detect
// the language. The model does not report what it detected, so results carry no
// `detectedLanguage`.

import Foundation
import VoixfulEngine
import VoixfulFullContext

extension Cohere2Engine: FullContextEngine {
    public static let displayName = "Cohere Transcribe 2"
    public static let identifierSuffix = "cohere2"
    public static let supportedLocales: [Locale] = [
        "ar-SA", "de-DE", "el-GR", "en-US", "es-ES", "fr-FR", "it-IT",
        "ja-JP", "ko-KR", "nl-NL", "pl-PL", "pt-BR", "vi-VN", "zh-CN",
    ].map { Locale(identifier: $0) }
}

public typealias Cohere2Transcriber = FullContextTranscriber<Cohere2Engine>
