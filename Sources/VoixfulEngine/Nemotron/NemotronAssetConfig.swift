// Per-asset Nemotron configuration, read from the `nemotron.json` bundled inside
// the `.aimodel` directory by convert/nemotron-streaming.
//
// The English-only asset (nvidia/nemotron-speech-streaming-en-0.6b) predates the
// sidecar, so a missing file means "English defaults": 1024-piece vocab + blank
// at 1024, 70-frame attention cache, no language prompt. The multilingual
// Nemotron 3.5 ASR asset ships the file with its larger vocab (13087 + blank),
// 56-frame attention cache and the language-prompt table its encoder's
// `lang_id` input expects. Same backend, same function names — only the shapes
// and the extra encoder input differ, so this is a sidecar rather than a new
// `ModelBackend` case.

import Foundation

public struct NemotronAssetConfig: Sendable, Equatable {
    /// RNN-T blank id (== number of SentencePiece pieces).
    public var blankId: Int32
    /// `cache_last_channel` state shape `[1, layers, leftContext, dModel]`.
    public var cacheLastChannelShape: [Int]
    /// `cache_last_time` state shape `[1, layers, dModel, convContext]`.
    public var cacheLastTimeShape: [Int]
    /// Whether the encoder functions take a `lang_id` `[numPrompts]` one-hot.
    public var hasLanguagePrompt: Bool
    /// Language prompt slots (BCP-47 tag -> slot), incl. `"auto"` when supported.
    public var promptDictionary: [String: Int]
    /// Prompt-kernel width (`num_prompts`).
    public var numPrompts: Int

    /// The English-only checkpoint's contract (no sidecar on disk).
    public static let englishDefault = NemotronAssetConfig(
        blankId: 1024,
        cacheLastChannelShape: [1, 24, 70, 1024],
        cacheLastTimeShape: [1, 24, 1024, 8],
        hasLanguagePrompt: false,
        promptDictionary: [:],
        numPrompts: LangID.dim)

    /// Slot for automatic language detection, if the asset supports it.
    public var autoPromptSlot: Int? { promptDictionary["auto"] }

    /// Resolve the prompt slot for `language` from the asset's own table. An
    /// asset that ships a table but lacks the locale is an error — falling back
    /// to another checkpoint's slot would condition the encoder on the wrong
    /// language. Only a sidecar without a table uses the built-in 3.5 mapping.
    public func promptSlot(for language: Language) throws -> Int {
        if promptDictionary.isEmpty { return LangID.slot(for: language) }
        guard let slot = promptDictionary[language.rawValue] else {
            throw ASRError.modelLoadFailed(
                "this Nemotron asset has no language prompt for \(language.rawValue)")
        }
        return slot
    }

    /// Load `<asset>/nemotron.json`; English defaults when absent.
    public static func load(modelURL: URL) throws -> NemotronAssetConfig {
        let url = modelURL.appendingPathComponent("nemotron.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return .englishDefault }
        let data = try Data(contentsOf: url)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ASRError.modelLoadFailed("nemotron.json is not a JSON object: \(url.path)")
        }
        var cfg = NemotronAssetConfig.englishDefault
        if let b = obj["blank_id"] as? Int { cfg.blankId = Int32(b) }
        if let s = obj["cache_last_channel_shape"] as? [Int], s.count == 4 { cfg.cacheLastChannelShape = s }
        if let s = obj["cache_last_time_shape"] as? [Int], s.count == 4 { cfg.cacheLastTimeShape = s }
        if let n = obj["num_prompts"] as? Int { cfg.numPrompts = n }
        if let d = obj["prompt_dictionary"] as? [String: Int] { cfg.promptDictionary = d }
        cfg.hasLanguagePrompt = (obj["language_prompt"] as? Bool) ?? !cfg.promptDictionary.isEmpty
        if cfg.hasLanguagePrompt && cfg.numPrompts != LangID.dim {
            throw ASRError.modelLoadFailed(
                "nemotron.json num_prompts=\(cfg.numPrompts); runtime supports \(LangID.dim)")
        }
        if let bad = cfg.promptDictionary.first(where: { !(0..<LangID.dim).contains($0.value) }) {
            throw ASRError.modelLoadFailed(
                "nemotron.json prompt slot \(bad.value) for \(bad.key) is outside 0..<\(LangID.dim)")
        }
        return cfg
    }
}
