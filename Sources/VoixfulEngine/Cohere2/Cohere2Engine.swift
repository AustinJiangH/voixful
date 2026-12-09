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
    /// Split-layout timestamp heads (`timestamps.aimodel`, `heads_<F>`), or nil.
    private let headsModel: AIModel?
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
    /// Companion fast-decoder asset inside the main asset directory.
    static let companionDecoderName = "decoder.aimodel"
    /// Unrolled decoder: `decode_k<K>` runs K greedy steps per dispatch.
    static let decodePrefix = "decode_k"

    /// The unrolled decode function to use: `VOIXFUL_COHERE2_UNROLL=<K>` picks
    /// one (`1` forces the single-step `step_cohere2`), else the largest K the
    /// asset has; nil when it has none.
    static func pickUnroll(available names: [String], override: String?) -> Int? {
        let ks = names.compactMap { n -> Int? in
            n.hasPrefix(decodePrefix) ? Int(n.dropFirst(decodePrefix.count)) : nil
        }.sorted()
        if let o = override.flatMap(Int.init) {
            return ks.contains(o) ? o : nil
        }
        return ks.last
    }

    private var decodeName: String {
        unroll.map { "\(Self.decodePrefix)\($0)" } ?? Self.stepName
    }

    /// Prompt prefill: `prefill_p<P>k<K>` runs the P-token prompt in one
    /// parallel pass plus K greedy steps (see the converter's
    /// `Cohere2PrefillDecodeForCoreAI`).
    struct Prefill: Equatable { let p: Int, k: Int; var name: String { "prefill_p\(p)k\(k)" } }

    static func pickPrefill(available names: [String]) -> Prefill? {
        names.compactMap { n -> Prefill? in
            guard n.hasPrefix("prefill_p"), let kIdx = n.lastIndex(of: "k"),
                  let p = Int(n[n.index(n.startIndex, offsetBy: 9)..<kIdx]),
                  let k = Int(n[n.index(after: kIdx)...]), p > 0, k > 0 else { return nil }
            return Prefill(p: p, k: k)
        }.max { ($0.k, $0.p) < ($1.k, $1.p) }
    }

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
    /// Steps per dispatch of the unrolled `decode_k<K>` function, or nil when
    /// the asset only has the single-step `step_cohere2` (pre-0.5.1 assets).
    private let unroll: Int?
    /// The companion's prompt-prefill function (only with `unroll`), or nil.
    private let prefill: Prefill?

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
        //
        // The fast decoder (`decode_k<K>`, see `decodeUnrolled`) may ship as a
        // companion asset inside this one, `decoder.aimodel/` — added to an
        // existing asset without re-exporting its encoder. When present it is
        // the decode instance; otherwise the asset's own functions are.
        let encKind = Self.encodeComputeKind, decKind = Self.decodeComputeKind
        let companion = modelURL.appendingPathComponent(Self.companionDecoderName)
        let env = ProcessInfo.processInfo.environment
        let hasCompanion = env["VOIXFUL_COHERE2_COMPANION"] != "0" && env["VOIXFUL_COHERE2_UNROLL"] != "1"
            && FileManager.default.fileExists(atPath: companion.appendingPathComponent("decoder.json").path)
        let encModel: AIModel
        let decModel: AIModel
        do {
            if hasCompanion {
                async let enc = Self.specialize(modelURL, Self.options(encKind))
                async let dec = Self.specialize(companion, Self.options(decKind))
                encModel = try await enc
                decModel = try await dec
            } else if encKind == decKind {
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
        if let c = aligner?.config.companion {
            do {
                self.headsModel = try await Self.specialize(modelURL.appendingPathComponent(c), Self.options(encKind))
            } catch {
                throw ASRError.modelLoadFailed("specialize(\(c)): \(error)")
            }
        } else {
            self.headsModel = nil
        }

        self.unroll = Self.pickUnroll(
            available: decModel.functionNames,
            override: ProcessInfo.processInfo.environment["VOIXFUL_COHERE2_UNROLL"])

        self.prefill = unroll == nil || env["VOIXFUL_COHERE2_PREFILL"] == "0"
            ? nil : Self.pickPrefill(available: decModel.functionNames)

        var kvType: NDArray.ScalarType = (m["kv_dtype"] as? String) == "float32" ? .float32 : .float16
        if let k = unroll, let desc = decModel.functionDescriptor(for: "\(Self.decodePrefix)\(k)"),
           case .ndArray(let nd)? = desc.inputDescriptor(of: "k_cache") {
            kvType = nd.scalarType == .float32 ? .float32 : .float16
        } else if let desc = decModel.functionDescriptor(for: Self.stepName),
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
        if name.hasPrefix("heads_"), let headsModel { return headsModel }
        return name.hasPrefix("encode_") ? model : decodeModel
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

    /// Load every function a session can need, in the background: the decoder
    /// and the smallest encoder window first (every pass needs them), then the
    /// larger windows in ascending order, so an utterance that grows past 8 s
    /// or 16 s does not pay a function load mid-dictation.
    /// `VOIXFUL_PREWARM=0` disables it, `=smallest` loads only the first two.
    ///
    /// User-initiated QoS, not utility: these loads are on the path to the
    /// user's next dictation, and at utility a background host process (the
    /// PrivoVoice helper) had them I/O-throttled into minutes — its first Nano
    /// use sat ~5 min in `prewarm()` with 2.7 s of CPU (a disk-writes report:
    /// 2.1 GB of file-backed memory dirtied by `MPSGraphPackage
    /// readResources` at "Effective Thread QoS Utility").
    public func prewarm() {
        let mode = ProcessInfo.processInfo.environment["VOIXFUL_PREWARM"]
        guard mode != "0" else { return }
        var names = [decodeName] + windows.map(\.encodeName)
        if mode == "smallest" { names = Array(names.prefix(2)) }
        if let prefill { names.insert(prefill.name, at: 1) }
        // (Split-layout timestamp heads, `heads_<F>`, are not prewarmed: each
        // loaded one holds ~50 MB of buffers (Nano: 0.35 GB for six) that
        // plain transcription never uses. They load on first timestamp use.)
        let todo = names.filter { loaded[$0] == nil && pending[$0] == nil }
        guard !todo.isEmpty else { return }
        let encModel = self.model, decModel = self.decodeModel, hModel = self.headsModel
        // One chain, in order: loads are serialized so the first two are not
        // slowed by the big windows competing with them.
        var previous: Task<InferenceFunction?, Never>?
        for name in todo {
            let target = name.hasPrefix("heads_") ? (hModel ?? decModel)
                : name.hasPrefix("encode_") ? encModel : decModel
            let after = previous
            let t = Task.detached(priority: .userInitiated) { [weak self] () -> InferenceFunction? in
                _ = await after?.value
                let f = (try? target.loadFunction(named: name)) ?? nil
                await self?.prewarmed(name, f)
                return f
            }
            pending[name] = t
            previous = t
        }
    }

    private func prewarmed(_ name: String, _ f: InferenceFunction?) {
        guard pending.removeValue(forKey: name) != nil, let f, loaded[name] == nil else { return }
        loaded[name] = f
    }

    /// Wall-clock phases of the last pass, in milliseconds (benchmarks, traces).
    public struct PassTiming: Sendable {
        public let audioSeconds: Double
        public let window: Int
        public let mel: Double, load: Double, encode: Double, decode: Double
        /// Generated tokens (excluding the prompt) and decoder dispatches.
        public let tokens: Int, dispatches: Int
    }
    public private(set) var lastPassTiming: PassTiming?

    /// True once a pass has completed on this engine: its functions are loaded
    /// and first-run costs paid, so the next pass costs only its compute.
    public var hasCompletedPass: Bool { completedPass }
    private var completedPass = false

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
        let split = timed?.config.companion != nil
        let encode = try await fn(split ? window.encodeName
                                  : timed?.functionName(melFrames: window.melFrames) ?? window.encodeName)
        let headsFn = split ? try await fn(timed!.functionName(melFrames: window.melFrames)) : nil
        let decodeFn = try await fn(decodeName)
        var prefillFn: InferenceFunction?
        if let p = prefill, promptIDs(language: language).count == p.p { prefillFn = try await fn(p.name) }
        let tLoad = CFAbsoluteTimeGetCurrent()
        try Task.checkCancellation()   // superseded during mel: skip the (uninterruptible) encode
        var encOut = try await encode.run(
            inputs: ["mel": melND, "length": lengthND],
            states: InferenceFunction.MutableViews())
        guard let crossK = encOut.remove("cross_k")?.ndArray,
              let crossV = encOut.remove("cross_v")?.ndArray else {
            throw ASRError.missingOutput("cross_k/cross_v")
        }
        var heads: Cohere2Aligner.HeadOutputs?
        if let headsFn {
            guard let hTS = encOut.remove("h_ts")?.ndArray, let hWB = encOut.remove("h_wb")?.ndArray else {
                throw ASRError.missingOutput("h_ts/h_wb")
            }
            var out = try await headsFn.run(inputs: ["h_ts": hTS, "h_wb": hWB, "mel": melND, "length": lengthND])
            guard let ctc = out.remove("ctc_logprobs")?.ndArray else { throw ASRError.missingOutput("ctc_logprobs") }
            heads = Cohere2Aligner.HeadOutputs(ctcLogProbs: ctc, boundary: out.remove("boundary")?.ndArray)
        } else if timed != nil {
            guard let ctc = encOut.remove("ctc_logprobs")?.ndArray else { throw ASRError.missingOutput("ctc_logprobs") }
            heads = Cohere2Aligner.HeadOutputs(ctcLogProbs: ctc, boundary: encOut.remove("boundary")?.ndArray)
        }
        let tEnc = CFAbsoluteTimeGetCurrent()
        // A superseded pass (cancelled while encoding) stops here instead of
        // decoding and holding the gate in front of the pass that replaced it.
        try Task.checkCancellation()

        let prompt = promptIDs(language: language)
        let encLen = Self.encoderFrames(melFrames: used)
        let ids: [Int32]
        dispatches = 0
        if let k = unroll {
            ids = try await decodeUnrolled(
                decodeFn, k: k, prefill: prefillFn, prompt: prompt, encLen: encLen, crossK: crossK, crossV: crossV)
        } else {
            ids = try await decode(
                decodeFn, prompt: prompt, encLen: encLen, crossK: crossK, crossV: crossV)
        }
        let tDec = CFAbsoluteTimeGetCurrent()
        completedPass = true
        lastPassTiming = PassTiming(
            audioSeconds: Double(audio.count) / 16_000, window: window.melFrames,
            mel: (tMel - t0) * 1000, load: (tLoad - tMel) * 1000,
            encode: (tEnc - tLoad) * 1000, decode: (tDec - tEnc) * 1000,
            tokens: ids.count, dispatches: dispatches)
        // Lossy: 128 raw-byte fallback tokens mean a decode cut at the position
        // cap or by the repetition guard can end mid-character; drop only the
        // broken bytes instead of the whole chunk.
        let text = detokenizer.decodeLossy(ids).trimmingCharacters(in: .whitespacesAndNewlines)

        if Self.trace {
            let line = String(
                format: "[cohere2/timing] audio=%.2fs lang=%@ window=%d frames=%d | mel=%.0fms load=%.0fms "
                    + "encode=%.0fms decode=%.0fms (%d tokens, %d dispatches of %d, %.1f ms/token)\n",
                Double(audio.count) / 16_000, language ?? "auto", window.melFrames, used,
                (tMel - t0) * 1000, (tLoad - tMel) * 1000, (tEnc - tLoad) * 1000, (tDec - tEnc) * 1000,
                ids.count + prompt.count, dispatches, unroll ?? 1,
                (tDec - tEnc) * 1000 / Double(ids.count + prompt.count))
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

    /// Dispatches in the last pass (trace only).
    private var dispatches = 0

    /// Repetition guard (same as Qwen3-ASR / Granite 5): a long sustained
    /// short-period cycle at the tail is a greedy loop on non-speech input.
    /// Returns the ids cut back to one period, or nil when there is no loop.
    static func repetitionCut(_ ids: [Int32]) -> [Int32]? {
        let window = 32
        guard ids.count >= window else { return nil }
        let tail = Array(ids.suffix(window))
        for period in 1...3 where (period..<window).allSatisfy({ tail[$0] == tail[$0 - period] }) {
            return Array(ids.dropLast(window - period))
        }
        return nil
    }

    /// Single-step decoder (`step_cohere2`, K/V caches as function states):
    /// step the prompt (positions 0..<prompt.count), then greedily until EOS.
    private func decode(
        _ step: InferenceFunction, prompt: [Int32], encLen: Int, crossK: NDArray, crossV: NDArray
    ) async throws -> [Int32] {
        func run(_ tok: Int32, _ pos: Int) async throws -> Int32 {
            dispatches += 1
            return try await runStep(step, tok: tok, pos: pos, encLen: encLen, crossK: crossK, crossV: crossV)
        }

        var tok: Int32 = 0
        for (pos, t) in prompt.enumerated() {
            try Task.checkCancellation()
            tok = try await run(t, pos)
        }
        var ids: [Int32] = []
        var pos = prompt.count
        while tok != eosId, pos < maxSeq {
            try Task.checkCancellation()   // a cancelled live refresh stops here
            if let cut = Self.repetitionCut(ids) { return cut }
            ids.append(tok)
            // The last position's output would be discarded: don't run it.
            if pos == maxSeq - 1 { break }
            tok = try await run(tok, pos)
            pos += 1
        }
        return ids
    }

    /// Unrolled decoder (`decode_k<K>`): K greedy steps per dispatch, the K/V
    /// caches plain inputs and the K new rows outputs (see the converter's
    /// `Cohere2DecodeForCoreAI`). Step j of a dispatch at `pos` feeds the known
    /// token for position pos + j when there is one (the prompt) and its own
    /// previous argmax otherwise, so the 6-token prompt and the first generated
    /// tokens share one dispatch. Tokens past EOS in the last dispatch are
    /// discarded (their cache rows are never attended: every pass masks rows
    /// at or beyond its own position).
    ///
    /// With `prefill` (`prefill_p<P>k<K>`, P = prompt.count), the first
    /// dispatch runs the whole prompt in one parallel pass plus K steps and
    /// returns K + 1 tokens and the cache rows for positions 0 ..< P + K.
    private func decodeUnrolled(
        _ fn: InferenceFunction, k: Int, prefill: InferenceFunction?, prompt: [Int32], encLen: Int,
        crossK: NDArray, crossV: NDArray
    ) async throws -> [Int32] {
        var seq = prompt
        var ids: [Int32] = []
        var pos = 0
        var encLenND = NDArray(shape: [1], scalarType: .int32)
        encLenND.setInt32(at: 0, to: Int32(encLen))
        if let prefill {
            var promptND = NDArray(shape: [prompt.count], scalarType: .int32)
            var pv = promptND.mutableView(as: Int32.self)
            pv.withUnsafeMutablePointer { p, _, _ in for (j, t) in prompt.enumerated() { p[j] = t } }
            dispatches += 1
            var out = try await prefill.run(
                inputs: ["toks": promptND, "enc_len": encLenND, "cross_k": crossK, "cross_v": crossV])
            guard let tokens = out.remove("tokens")?.ndArray,
                  let newK = out.remove("new_k")?.ndArray,
                  let newV = out.remove("new_v")?.ndArray else {
                throw ASRError.missingOutput("tokens/new_k/new_v")
            }
            let n = tokens.shape[0]           // K + 1
            let rows = newK.shape[2]          // P + K
            writeRows(newK, into: &kCache, at: 0, rows: rows, k: rows)
            writeRows(newV, into: &vCache, at: 0, rows: rows, k: rows)
            let produced: [Int32] = tokens.view(as: Int32.self).withUnsafePointer { p, _, _ in
                (0..<n).map { p[$0] }
            }
            // produced[j] predicts position prompt.count + j; the last one is
            // the next dispatch's forced input (its row is not cached yet).
            for t in produced {
                if t == eosId { return ids }
                if let cut = Self.repetitionCut(ids) { return cut }
                seq.append(t)
                ids.append(t)
            }
            pos = rows
        }
        var toksND = NDArray(shape: [k], scalarType: .int32)
        var nfND = NDArray(shape: [1], scalarType: .int32)
        var posND = NDArray(shape: [1], scalarType: .int32)
        while pos < maxSeq {
            try Task.checkCancellation()   // a cancelled live refresh stops here
            let nf = min(seq.count - pos, k)
            var tv = toksND.mutableView(as: Int32.self)
            tv.withUnsafeMutablePointer { p, _, _ in
                for j in 0..<k { p[j] = j < nf ? seq[pos + j] : 0 }
            }
            nfND.setInt32(at: 0, to: Int32(nf))
            posND.setInt32(at: 0, to: Int32(pos))
            dispatches += 1
            var out = try await fn.run(
                inputs: ["toks": toksND, "nforced": nfND, "pos": posND, "enc_len": encLenND,
                         "cross_k": crossK, "cross_v": crossV, "k_cache": kCache, "v_cache": vCache])
            guard let tokens = out.remove("tokens")?.ndArray,
                  let newK = out.remove("new_k")?.ndArray,
                  let newV = out.remove("new_v")?.ndArray else {
                throw ASRError.missingOutput("tokens/new_k/new_v")
            }
            let rows = min(k, maxSeq - pos)
            writeRows(newK, into: &kCache, at: pos, rows: rows, k: k)
            writeRows(newV, into: &vCache, at: pos, rows: rows, k: k)
            let produced: [Int32] = tokens.view(as: Int32.self).withUnsafePointer { p, _, _ in
                (0..<k).map { p[$0] }
            }
            // tokens[j] predicts position pos + j + 1. While known tokens
            // remain past this dispatch (a prompt/prefix longer than K), it
            // generated nothing; otherwise the new ones start where the known
            // sequence ends (j = nf - 1).
            let known = seq.count
            for j in (nf - 1)..<k where pos + nf == known {
                if pos + j + 1 >= maxSeq { return ids }
                let t = produced[j]
                if t == eosId { return ids }
                if let cut = Self.repetitionCut(ids) { return cut }
                seq.append(t)
                ids.append(t)
            }
            pos += k
        }
        return ids
    }

    /// Copy `rows` new cache rows ([L, KV, K, D]) into the cache ([L, KV, S, D])
    /// at sequence position `pos`. Element size is 2 (fp16) or 4 (fp32) bytes.
    private func writeRows(_ src: NDArray, into dst: inout NDArray, at pos: Int, rows: Int, k: Int) {
        let es = dst.scalarType == .float32 ? 4 : 2
        let planes = numLayers * kvHeads
        let rowBytes = headDim * es
        let s = maxSeq
        src.rawView().withUnsafeBytes { sp, _, _ in
            dst.mutableRawView().withUnsafeMutableBytes { dp, _, _ in
                for plane in 0..<planes {
                    (dp + (plane * s + pos) * rowBytes).copyMemory(
                        from: sp + plane * k * rowBytes, byteCount: rows * rowBytes)
                }
            }
        }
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
