// Cohere Transcribe 2 engine (Nano 450M and 2.0 2B) — `cohere_asr_v2`, an
// attention encoder-decoder: FastConformer encoder (RoPE, QK RMSNorm, SwiGLU,
// conv subsampling x8) + a small grouped-query Transformer decoder that
// cross-attends the encoder. One engine serves both sizes; every dimension comes
// from the bundled `cohere2.json`.
//
// Transcription: host log-mel (`Cohere2Mel`, the processor's exact front end) ->
// encode_<F> (encoder + projector + every decoder layer's cross-attention K/V,
// padded to the largest window's frame count) -> step_cohere2 over the 6-token
// decoder prompt, then greedy steps until <|endoftext|> -> byte-table
// detokenize (`tokens.json`).
//
// Prompt: `▁ <|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|>`.
// The language token comes from the caller's locale when it is one of the 14
// supported languages; `auto`/`und`/`mul` or an unsupported locale selects
// `<|unklang|>` (model-side language detection). The model does not report the
// language it detected, so `Transcript.language` stays nil. The transcript mode
// defaults to `clean` (no fillers / repetitions — the punctuated, readable style
// the other backends produce); `VOIXFUL_COHERE2_MODE=verbatim` selects upstream's
// default verbatim mode.
//
// K/V caches are engine-owned NDArrays passed as function states to every step
// (one-hot blend writes in the shallow step graph). Detection keys this backend
// on the distinctive `step_cohere2` function name.

import CoreAI
import Foundation
import os.log
import VoixfulSpeech

public actor Cohere2Engine {
    private let model: AIModel                        // encoder instance
    private let decodeModel: AIModel                  // decoder instance (see init)
    private let detokenizer: GraniteBPEDetokenizer    // generic id -> bytes table
    private let mel: Cohere2Mel
    private var loaded: [String: InferenceFunction] = [:]
    private var pending: [String: Task<InferenceFunction?, Never>] = [:]

    struct Window {
        let melFrames: Int
        let encFrames: Int
        var encodeName: String { "encode_\(melFrames)" }
    }

    private let windows: [Window]   // ascending
    private let eosId: Int32
    private let maxSeq: Int
    private let numLayers: Int
    private let kvHeads: Int
    private let headDim: Int
    private let promptPrefix: [Int32]
    private let modeId: Int32
    private let languageIds: [String: Int32]
    private let unklangId: Int32
    private let hop: Int
    /// Word timestamps (`encode_ts_<F>` + sidecars); nil for a text-only asset.
    private let aligner: Cohere2Aligner?
    /// Whether this asset carries the alignment heads (`transcribe(..., wordTimestamps: true)`
    /// fills `Transcript.segments`; otherwise segments stay empty).
    public nonisolated let supportsWordTimestamps: Bool

    static let stepName = "step_cohere2"

    /// Language codes the model was trained on (its prompt's language slot).
    public static let languages = ["ar", "de", "el", "en", "es", "fr", "it", "ja",
                                   "ko", "nl", "pl", "pt", "vi", "zh"]
    /// BCP-47 tags that explicitly request language detection — the shared
    /// `Locale.autoDetectIdentifiers` (`auto`/`und`/`mul`).
    public static var autoDetectTags: Set<String> { Locale.autoDetectIdentifiers }

    /// The prompt language for `locale`: its language code when the model
    /// supports it, else nil (auto-detect via `<|unklang|>`).
    ///
    /// - `auto`/`und`/`mul` (`Locale.autoDetect`) and nil select auto-detect.
    /// - A locale outside the 14 supported languages (e.g. `ru-RU`) ALSO falls
    ///   back to auto-detect rather than failing: the model then transcribes
    ///   in whichever supported language it hears (it cannot output Russian).
    ///   Check `isSupported(_:)` / `languages` to surface this to a user.
    /// - `cmn` and `yue` (Cantonese) map to `zh`: the model has one Chinese
    ///   token, trained on Mandarin; Cantonese speech comes out as written
    ///   Chinese at best.
    public static func promptLanguage(for locale: Locale?) -> String? {
        guard let locale, !locale.isAutoDetect else { return nil }
        guard let code = locale.language.languageCode?.identifier.lowercased() else { return nil }
        let mapped = code == "cmn" || code == "yue" ? "zh" : code
        return languages.contains(mapped) ? mapped : nil
    }

    /// Whether `locale` selects one of the model's languages (or explicitly
    /// asks for auto-detect). False means it silently falls back to auto.
    public static func isSupported(_ locale: Locale) -> Bool {
        locale.isAutoDetect || promptLanguage(for: locale) != nil
    }

    /// Warm-up buffer (resident models, tests): 0.5 s of deterministic
    /// low-level white noise (uniform, peak 1e-4 = -80 dBFS). Digital silence
    /// would return "" before the encoder (see `Cohere2Mel`'s no-signal guard);
    /// this passes the guard, runs `encode_<smallest>` and the 6-step prompt
    /// through `step_cohere2`, and decodes to nothing on both sizes.
    public static let warmUpAudio: [Float] = {
        var state: UInt32 = 0x9E37_79B9
        return (0..<8_000).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223   // LCG (Numerical Recipes)
            return (Float(state >> 8) / Float(1 << 24) * 2 - 1) * 1e-4
        }
    }()

    /// Largest single-pass audio: the biggest encoder window (35 s on the
    /// standard asset = upstream's `max_audio_clip_s`).
    public nonisolated let maxAudioSamples: Int

    private var kCache: NDArray
    private var vCache: NDArray

    private static let trace = ProcessInfo.processInfo.environment["COHERE2_TRACE"] != nil

    public init(modelURL: URL, piecesURL: URL) async throws {
        _ = piecesURL  // self-contained: cohere2.json + tokens.json + mel_filters.f32
        let manifestURL = modelURL.appendingPathComponent("cohere2.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (m["format"] as? Int) == 1,
              let eos = m["eos_id"] as? Int,
              let maxSeq = m["max_seq"] as? Int,
              let numLayers = m["num_layers"] as? Int,
              let kvHeads = m["kv_heads"] as? Int,
              let headDim = m["head_dim"] as? Int,
              let nMels = m["n_mels"] as? Int,
              let nFFT = m["n_fft"] as? Int,
              let winLength = m["win_length"] as? Int,
              let hop = m["hop"] as? Int,
              let preemph = m["preemphasis"] as? Double,
              let prefix = m["prompt_prefix"] as? [Int],
              let modeIds = m["mode_ids"] as? [String: Int],
              let langIds = m["language_ids"] as? [String: Int],
              let unklang = m["unklang_id"] as? Int,
              let windowList = m["windows"] as? [[String: Any]]
        else {
            throw ASRError.modelLoadFailed("missing/malformed cohere2.json in \(modelURL.path)")
        }
        self.eosId = Int32(eos)
        self.maxSeq = maxSeq
        self.numLayers = numLayers
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.hop = hop
        self.promptPrefix = prefix.map(Int32.init)
        let mode = ProcessInfo.processInfo.environment["VOIXFUL_COHERE2_MODE"]?.lowercased()
            ?? (m["default_mode"] as? String) ?? "clean"
        guard let modeId = modeIds[mode] ?? modeIds["clean"] else {
            throw ASRError.modelLoadFailed("cohere2.json has no transcript mode '\(mode)'")
        }
        self.modeId = Int32(modeId)
        self.languageIds = langIds.mapValues(Int32.init)
        self.unklangId = Int32(unklang)
        self.windows = windowList.compactMap { w in
            guard let f = w["mel_frames"] as? Int, let e = w["enc_frames"] as? Int else { return nil }
            return Window(melFrames: f, encFrames: e)
        }.sorted { $0.melFrames < $1.melFrames }
        guard let largest = windows.last else {
            throw ASRError.modelLoadFailed("cohere2.json has no windows")
        }
        self.maxAudioSamples = largest.melFrames * hop
        self.detokenizer = try GraniteBPEDetokenizer(
            tokensURL: modelURL.appendingPathComponent("tokens.json"))
        self.aligner = try Cohere2Aligner.load(modelURL: modelURL, hop: hop)
        self.supportsWordTimestamps = aligner != nil
        self.mel = try Cohere2Mel(
            filtersURL: modelURL.appendingPathComponent("mel_filters.f32"),
            nMels: nMels, nFFT: nFFT, winLength: winLength, hop: hop, preemphasis: Float(preemph))

        // Two specialized instances of the SAME asset so the encoder and the
        // decoder can land on different compute units (Core AI has no
        // per-function placement API). Coalesces to one when both resolve to the
        // same unit. Defaults measured — see convert/cohere-transcribe-2/README.md.
        let encKind = Self.encodeComputeKind, decKind = Self.decodeComputeKind
        let encModel: AIModel
        let decModel: AIModel
        do {
            if encKind == decKind {
                encModel = try await Self.specialize(modelURL, Self.options(encKind))
                decModel = encModel
            } else {
                async let enc = Self.specialize(modelURL, Self.options(encKind))
                async let dec = Self.specialize(modelURL, Self.options(decKind))
                encModel = try await enc
                decModel = try await dec
            }
        } catch {
            throw ASRError.modelLoadFailed("specialize(\(modelURL.path)): \(error)")
        }
        self.model = encModel
        self.decodeModel = decModel

        var kvType: NDArray.ScalarType = (m["kv_dtype"] as? String) == "float32" ? .float32 : .float16
        if let desc = decModel.functionDescriptor(for: Self.stepName),
           case .ndArray(let nd)? = desc.stateDescriptor(of: "k_cache") {
            kvType = nd.scalarType == .float32 ? .float32 : .float16
        }
        let shape = [numLayers, kvHeads, maxSeq, headDim]
        self.kCache = NDArray(shape: shape, scalarType: kvType)
        self.vCache = NDArray(shape: shape, scalarType: kvType)
        if kvType == .float16 {
            kCache.zeroFloat16()
            vCache.zeroFloat16()
        } else {
            kCache.zeroFloat32()
            vCache.zeroFloat32()
        }
    }

    // MARK: - Geometry (pure; unit-testable)

    /// Encoder frames for `melFrames` (three k3/s2/p1 convs: (n - 1) / 2 + 1).
    static func encoderFrames(melFrames: Int) -> Int {
        var n = melFrames
        for _ in 0..<3 { n = (n - 1) / 2 + 1 }
        return n
    }

    /// The decoder prompt for a language code (nil = auto-detect).
    func promptIDs(language: String?) -> [Int32] {
        let lang = language.flatMap { languageIds[$0] } ?? unklangId
        return promptPrefix + [modeId, lang]
    }

    // MARK: - Compute placement

    private enum ComputeKind: Equatable { case cpu, gpu, ane, auto }

    private static func kind(from env: String?) -> ComputeKind? {
        switch env?.lowercased() {
        case "cpu": return .cpu
        case "gpu": return .gpu
        case "ane", "neuralengine", "neural-engine": return .ane
        case "auto", "default": return .auto
        default: return nil
        }
    }

    /// Encoder placement. `VOIXFUL_COMPUTE` overrides.
    private static var encodeComputeKind: ComputeKind {
        kind(from: ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE"]) ?? defaultEncodeKind
    }
    /// Decoder placement. `VOIXFUL_COMPUTE_DECODE` overrides; else follows
    /// `VOIXFUL_COMPUTE` when set; else the measured default.
    private static var decodeComputeKind: ComputeKind {
        if let d = kind(from: ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE_DECODE"]) { return d }
        if let c = kind(from: ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE"]) { return c }
        return defaultDecodeKind
    }
    private static let defaultEncodeKind: ComputeKind = .ane
    private static let defaultDecodeKind: ComputeKind = .ane

    private static func options(_ k: ComputeKind) -> SpecializationOptions {
        switch k {
        case .cpu: return SpecializationOptions(preferredComputeUnitKind: .cpu)
        case .gpu: return SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .ane: return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .auto: return .default
        }
    }

    private static func specialize(_ url: URL, _ opts: SpecializationOptions) async throws -> AIModel {
        if let cached = try AIModelCache.default.model(for: url, options: opts) {
            return cached
        }
        return try await AIModel.specialize(
            contentsOf: url, options: opts,
            cache: AIModelCache.default, cachePolicy: .persistent)
    }

    private func modelFor(_ name: String) -> AIModel {
        name.hasPrefix("encode_") ? model : decodeModel
    }

    private func fn(_ name: String) async throws -> InferenceFunction {
        if let f = loaded[name] { return f }
        if let t = pending.removeValue(forKey: name) {
            if let f = await t.value {
                loaded[name] = f
                return f
            }
        }
        guard let f = try modelFor(name).loadFunction(named: name) else {
            throw ASRError.missingFunction(name)
        }
        loaded[name] = f
        return f
    }

    public func prewarm() {
        guard ProcessInfo.processInfo.environment["VOIXFUL_PREWARM"] != "0" else { return }
        guard let smallest = windows.first else { return }
        let encModel = self.model, decModel = self.decodeModel
        for name in [smallest.encodeName, Self.stepName] where loaded[name] == nil && pending[name] == nil {
            let target = name.hasPrefix("encode_") ? encModel : decModel
            pending[name] = Task.detached(priority: .utility) {
                (try? target.loadFunction(named: name)) ?? nil
            }
        }
    }

    // MARK: - Transcribe

    /// One transcription at a time: the K/V caches and the lazy function tables
    /// live on the actor, and actor reentrancy would otherwise let an
    /// overlapping call (a live refresh still draining when finalize starts)
    /// overwrite them mid-decode.
    private let transcribeGate = SerialGate()

    public func transcribe(audio: [Float]) async throws -> Transcript {
        try await transcribe(audio: audio, locale: nil)
    }

    public func transcribe(audio: [Float], locale: Locale?) async throws -> Transcript {
        if let locale, !Self.isSupported(locale) { warnUnsupported(locale) }
        let language = Self.promptLanguage(for: locale)
        return try await transcribeGate.withLock {
            try await self.transcribeLocked(audio: audio, language: language)
        }
    }

    /// `transcribe(audio:locale:)` that also times every word into
    /// `Transcript.segments` (seconds from the start of `audio`) when
    /// `wordTimestamps` is set and the asset has the alignment heads
    /// (`supportsWordTimestamps`). Opt-in: it runs `encode_ts_<F>` (the encoder
    /// plus the heads) instead of `encode_<F>`, so plain transcription pays nothing.
    public func transcribe(audio: [Float], locale: Locale?, wordTimestamps: Bool) async throws -> Transcript {
        if let locale, !Self.isSupported(locale) { warnUnsupported(locale) }
        let language = Self.promptLanguage(for: locale)
        return try await transcribeGate.withLock {
            try await self.transcribeLocked(audio: audio, language: language, wordTimestamps: wordTimestamps)
        }
    }

    private let logger = Logger(subsystem: "VoixfulEngine", category: "Cohere2")
    private var warnedLocales: Set<String> = []

    /// One log line per unsupported locale per engine: it silently falls back
    /// to auto-detect, which a caller may not expect.
    private func warnUnsupported(_ locale: Locale) {
        guard warnedLocales.insert(locale.identifier).inserted else { return }
        logger.notice("""
            Cohere Transcribe 2 does not support locale \(locale.identifier, privacy: .public); \
            falling back to language auto-detect
            """)
    }

    private func transcribeLocked(audio: [Float], language: String?,
                                  wordTimestamps: Bool = false) async throws -> Transcript {
        let t0 = CFAbsoluteTimeGetCurrent()
        // Never more than one window: the caller (LongForm) segments longer audio.
        let clip = audio.count > maxAudioSamples ? Array(audio[..<maxAudioSamples]) : audio
        guard let (feats, valid) = mel.features(clip) else {
            return Transcript(text: "", segments: [], language: nil)
        }
        let window = windows.first(where: { valid <= $0.melFrames }) ?? windows[windows.count - 1]
        let used = min(valid, window.melFrames)
        let nMels = mel.nMels

        var melND = NDArray(shape: [1, nMels, window.melFrames], scalarType: .float32)
        var mv = melND.mutableView(as: Float.self)
        mv.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: nMels * window.melFrames)
            feats.withUnsafeBufferPointer { src in
                for b in 0..<nMels {
                    ptr.advanced(by: b * window.melFrames)
                        .update(from: src.baseAddress!.advanced(by: b * valid), count: used)
                }
            }
        }
        var lengthND = NDArray(shape: [1], scalarType: .int32)
        lengthND.setInt32(at: 0, to: Int32(used))
        let tMel = CFAbsoluteTimeGetCurrent()

        let timed = wordTimestamps ? aligner : nil
        let encode = try await fn(timed?.functionName(melFrames: window.melFrames) ?? window.encodeName)
        let tLoad = CFAbsoluteTimeGetCurrent()
        try Task.checkCancellation()   // superseded during mel: skip the (uninterruptible) encode
        var encOut = try await encode.run(
            inputs: ["mel": melND, "length": lengthND],
            states: InferenceFunction.MutableViews())
        guard let crossK = encOut.remove("cross_k")?.ndArray,
              let crossV = encOut.remove("cross_v")?.ndArray else {
            throw ASRError.missingOutput("cross_k/cross_v")
        }
        let heads = try timed.map { _ -> Cohere2Aligner.HeadOutputs in
            guard let ctc = encOut.remove("ctc_logprobs")?.ndArray else { throw ASRError.missingOutput("ctc_logprobs") }
            return Cohere2Aligner.HeadOutputs(ctcLogProbs: ctc, boundary: encOut.remove("boundary")?.ndArray)
        }
        let tEnc = CFAbsoluteTimeGetCurrent()
        // A superseded pass (cancelled while encoding) stops here instead of
        // decoding and holding the gate in front of the pass that replaced it.
        try Task.checkCancellation()

        let prompt = promptIDs(language: language)
        let ids = try await decode(
            prompt: prompt, encLen: Self.encoderFrames(melFrames: used),
            crossK: crossK, crossV: crossV)
        let tDec = CFAbsoluteTimeGetCurrent()
        // Lossy: 128 raw-byte fallback tokens mean a decode cut at the position
        // cap or by the repetition guard can end mid-character; drop only the
        // broken bytes instead of the whole chunk.
        let text = detokenizer.decodeLossy(ids).trimmingCharacters(in: .whitespacesAndNewlines)

        if Self.trace {
            let line = String(
                format: "[cohere2/timing] audio=%.2fs lang=%@ window=%d frames=%d | mel=%.0fms load=%.0fms "
                    + "encode=%.0fms decode=%.0fms (%d steps, %.1f ms/step)\n",
                Double(audio.count) / 16_000, language ?? "auto", window.melFrames, used,
                (tMel - t0) * 1000, (tLoad - tMel) * 1000, (tEnc - tLoad) * 1000, (tDec - tEnc) * 1000,
                ids.count + prompt.count, (tDec - tEnc) * 1000 / Double(ids.count + prompt.count))
            FileHandle.standardError.write(Data(line.utf8))
            FileHandle.standardError.write(Data("[cohere2/ids] \(ids.map(String.init).joined(separator: " "))\n".utf8))
        }
        var segments: [Transcript.Segment] = []
        if let timed, let heads {
            segments = timed.segments(
                text: text, pieces: ids.map { detokenizer.decodeLossy([$0]) }, language: language,
                heads: heads, encFrames: Self.encoderFrames(melFrames: used), melFrames: used)
        }
        return Transcript(text: text, segments: segments, language: nil)
    }

    // MARK: - Decode

    /// Step the prompt (positions 0..<prompt.count), then greedily until EOS.
    private func decode(prompt: [Int32], encLen: Int, crossK: NDArray, crossV: NDArray) async throws -> [Int32] {
        let step = try await fn(Self.stepName)
        func run(_ tok: Int32, _ pos: Int) async throws -> Int32 {
            try await runStep(step, tok: tok, pos: pos, encLen: encLen, crossK: crossK, crossV: crossV)
        }

        var tok: Int32 = 0
        for (pos, t) in prompt.enumerated() {
            tok = try await run(t, pos)
        }
        var ids: [Int32] = []
        var pos = prompt.count
        while tok != eosId, pos < maxSeq {
            try Task.checkCancellation()   // a cancelled live refresh stops here
            // Repetition guard (same as Qwen3-ASR / Granite 5): stop on a long
            // sustained short-period cycle — a greedy loop on non-speech input.
            let repeatWindow = 32
            if ids.count >= repeatWindow {
                let tail = Array(ids.suffix(repeatWindow))
                for period in 1...3
                where (period..<repeatWindow).allSatisfy({ tail[$0] == tail[$0 - period] }) {
                    return Array(ids.dropLast(repeatWindow - period))
                }
            }
            ids.append(tok)
            // The last position's output would be discarded: don't run it.
            if pos == maxSeq - 1 { break }
            tok = try await run(tok, pos)
            pos += 1
        }
        return ids
    }

    private func runStep(
        _ step: InferenceFunction, tok: Int32, pos: Int, encLen: Int, crossK: NDArray, crossV: NDArray
    ) async throws -> Int32 {
        var tokND = NDArray(shape: [1], scalarType: .int32)
        tokND.setInt32(at: 0, to: tok)
        var posND = NDArray(shape: [1], scalarType: .int32)
        posND.setInt32(at: 0, to: Int32(pos))
        var encLenND = NDArray(shape: [1], scalarType: .int32)
        encLenND.setInt32(at: 0, to: Int32(encLen))
        var st = InferenceFunction.MutableViews()
        st.insert(&kCache, for: "k_cache")
        st.insert(&vCache, for: "v_cache")
        var out = try await step.run(
            inputs: ["tok": tokND, "pos": posND, "enc_len": encLenND,
                     "cross_k": crossK, "cross_v": crossV],
            states: st)
        guard let nxt = out.remove("token")?.ndArray else { throw ASRError.missingOutput("token") }
        return nxt.view(as: Int32.self).withUnsafePointer { p, _, _ in p[0] }
    }
}
