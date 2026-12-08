// 128-dim language-prompt one-hot for the multilingual Nemotron 3.5 ASR checkpoint
// (`nvidia/nemotron-3.5-asr-streaming-0.6b`).
//
// NeMo's `EncDecRNNTBPEModelWithPrompt` broadcasts a 128-dim one-hot "prompt"
// over time, concatenates it with the 1024-dim encoder output and projects the
// result back to 1024 with `prompt_kernel` (an MLP) before the RNN-T joint. The
// converted asset bakes that fusion into its `encode*` functions, which then take
// the one-hot as a `lang_id` input of shape `[128]` (see
// convert/nemotron-streaming/nemotron_convert/models.py).
//
// The slot index is NOT the `Language` declaration order: it is the checkpoint's
// own `model_defaults.prompt_dictionary` (read from the .nemo config; the HF
// `processor_config.json` carries the same table). Slot 101 is `auto` — the model
// detects the language itself and emits a `<xx-XX>` tag after the terminal
// punctuation. 128 is the prompt-kernel width; unused slots are reserved.
//
// The English-only checkpoint has no prompt input, so none of this applies to
// it — the engine only feeds `lang_id` to assets whose encoder declares it.

import CoreAI
import Foundation
import VoixfulSpeech

/// Stateless namespace for building the 128-dim language one-hot vector the
/// multilingual encoder's prompt kernel consumes.
public struct LangID: Sendable {

    /// Prompt-kernel input dimensionality (`num_prompts` in the checkpoint).
    public static let dim: Int = 128

    /// Prompt slot for automatic language detection (`prompt_dictionary["auto"]`,
    /// also the checkpoint's `default_prompt_id`).
    public static let autoSlot: Int = 101

    /// `Language` -> prompt slot, copied from the checkpoint's
    /// `model_defaults.prompt_dictionary` (verified against the .nemo config of
    /// nvidia/nemotron-3.5-asr-streaming-0.6b). Assets may override this with the
    /// `prompt_dictionary` in their bundled `nemotron.json`.
    public static let defaultSlots: [Language: Int] = [
        .enUS: 0, .enGB: 1, .esES: 2, .esUS: 3, .zhCN: 4, .hiIN: 6, .arAR: 7,
        .frFR: 8, .deDE: 9, .jaJP: 10, .ruRU: 11, .ptBR: 12, .ptPT: 13, .koKR: 14,
        .itIT: 15, .nlNL: 16, .plPL: 17, .trTR: 18, .ukUA: 19, .roRO: 20, .elGR: 21,
        .csCZ: 22, .huHU: 23, .svSE: 24, .daDK: 25, .fiFI: 26, .skSK: 28, .hrHR: 29,
        .bgBG: 30, .ltLT: 31, .thTH: 32, .viVN: 33, .etEE: 60, .lvLV: 61, .slSI: 62,
        .heIL: 64, .frCA: 100, .mtMT: 102, .nbNO: 103, .nnNO: 104,
    ]

    /// The prompt slot for `language` in the checkpoint's prompt dictionary.
    public static func slot(for language: Language) -> Int {
        // Every `Language` case is in the table (asserted by LanguageTests).
        defaultSlots[language] ?? 0
    }

    /// Build the `[128]` `.float32` one-hot for `language`.
    public static func oneHot(_ language: Language) -> NDArray {
        oneHot(slot: slot(for: language))
    }

    /// Build the `[128]` `.float32` one-hot with `slot` set to 1.0.
    public static func oneHot(slot: Int) -> NDArray {
        precondition(slot >= 0 && slot < dim, "prompt slot \(slot) out of range 0..<\(dim)")
        var array = NDArray(shape: [dim], scalarType: .float32)
        // NDArray contents are unspecified on allocation: zero, then set.
        array.zeroFloat32()
        array.setFloat32(at: slot, to: 1.0)
        return array
    }
}

extension Language {
    /// BCP-47 tags that request automatic language detection on the
    /// multilingual Nemotron 3.5 asset (`auto` is NeMo's own key; `und` /
    /// `mul` are the standard "undetermined" / "multiple" codes). The one
    /// source of truth is `Locale.autoDetectIdentifiers` (VoixfulSpeech).
    public static var autoDetectTags: Set<String> { Locale.autoDetectIdentifiers }

    /// Parse a locale tag into the language to condition on plus whether auto
    /// detection was requested. Auto falls back to `.enUS` for assets without a
    /// language prompt (the English-only checkpoint). `nil` = unsupported tag.
    public static func resolve(bcp47 tag: String) -> (language: Language, autoDetect: Bool)? {
        if autoDetectTags.contains(tag) { return (.enUS, true) }
        guard let language = Language(rawValue: tag) else { return nil }
        return (language, false)
    }
}
