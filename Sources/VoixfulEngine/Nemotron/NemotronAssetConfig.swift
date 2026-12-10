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
    /// v2 assets (convert/nemotron-streaming `convert_v2`): the encode functions
    /// and their NeMo chunk contract. Empty for the legacy assets.
    public var encodeWindows: [EncodeWindow] = []
    /// Mel frames of the previous chunk each v2 encode call starts with (NeMo's
    /// pre-encode cache, 9); 0 for the legacy assets.
    public var preEncodeFrames: Int = 0
    /// v2: an utterance's first chunk per tier (`8·(r+1)-7` mel frames, no
    /// pre-encode cache, nothing dropped — NeMo's default streaming buffer).
    public var firstWindows: [EncodeWindow] = []

    /// One fixed-shape v2 encode function: `preEncodeFrames + 8·(rightContext+1)·subChunks`
    /// mel frames in, `(rightContext+1)·subChunks` encoder frames out, traced under the
    /// att-context tier [left, rightContext].
    public struct EncodeWindow: Sendable, Equatable {
        public var name: String
        public var rightContext: Int
        public var subChunks: Int
        public var melFrames: Int
        public var outFrames: Int
        /// New mel frames per call (`melFrames - preEncodeFrames`).
        public var shift: Int { 8 * outFrames }
    }

    /// True for the v2 assets (NeMo chunk contract, NeMo mel sidecar).
    public var isV2: Bool { !encodeWindows.isEmpty && preEncodeFrames > 0 }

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
        if let p = obj["pre_encode_frames"] as? Int, let ws = obj["windows"] as? [[String: Any]] {
            cfg.preEncodeFrames = p
            cfg.encodeWindows = ws.compactMap { w in
                guard let n = w["name"] as? String, let r = w["right_context"] as? Int,
                      let k = w["sub_chunks"] as? Int, let mf = w["mel_frames"] as? Int,
                      let of = w["out_frames"] as? Int, mf == p + 8 * of, of == (r + 1) * k
                else { return nil }
                return EncodeWindow(name: n, rightContext: r, subChunks: k, melFrames: mf, outFrames: of)
            }
            if cfg.encodeWindows.count != ws.count {
                throw ASRError.modelLoadFailed("nemotron.json: malformed v2 encode window table")
            }
            let fs = obj["first_windows"] as? [[String: Any]] ?? []
            cfg.firstWindows = fs.compactMap { w in
                guard let n = w["name"] as? String, let r = w["right_context"] as? Int,
                      let mf = w["mel_frames"] as? Int, let of = w["out_frames"] as? Int,
                      of == r + 1, mf == 8 * of - 7
                else { return nil }
                return EncodeWindow(name: n, rightContext: r, subChunks: 1, melFrames: mf, outFrames: of)
            }
            if cfg.firstWindows.count != fs.count {
                throw ASRError.modelLoadFailed("nemotron.json: malformed v2 first-chunk window table")
            }
        }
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
