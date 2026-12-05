// ZONOS3-Mini text-to-speech engine (Zyphra; Apache-2.0 weights, MIT code).
//
// Text -> SuperBPE ids -> prompt rows [speaker | 3 conditions | text | 3 silence]
// -> the LM (prefill_zonos3_<T> blocks + step_zonos3, all state functional and
// host-owned) -> 10 delayed codebooks at 15 Hz, sampled on the host -> the
// ZAC-1 decoder (decode_zac_<n> chunks: RVQ lookup + causal transformer
// 15 -> 240 Hz + iSTFT head) -> host overlap-add iSTFT + FIR mixer + resampler
// -> 44.1 kHz PCM, streamed in chunks as the frames complete.
//
// State the host owns per generation: 9 GDN conv histories [1536, 3] and
// recurrent states [4, 128, 128] (fp32), the 2 attention layers' K/V caches
// [maxSeq, 4, 32] (masked by position), and the codec stream's conv histories
// and K/V windows. Every graph takes state as inputs and returns the new state
// as outputs (no in-graph state writes). `step_zonos3` is the detection key.

import CoreAI
import Foundation

public struct Zonos3Request: Sendable {
    public var text: String
    public var voice: Int                     // index into config.voices
    public var speakingRateBucket: Int?       // 0..29, nil = unknown
    public var seed: UInt64
    public var sampling: Zonos3SamplingParams
    public var maxFrames: Int?

    public init(text: String, voice: Int, speakingRateBucket: Int? = nil, seed: UInt64,
                sampling: Zonos3SamplingParams = .upstream, maxFrames: Int? = nil) {
        self.text = text
        self.voice = voice
        self.speakingRateBucket = speakingRateBucket
        self.seed = seed
        self.sampling = sampling
        self.maxFrames = maxFrames
    }
}

public struct Zonos3Stats: Sendable {
    public var segments = 0
    public var frames = 0
    public var samples = 0
    public var firstAudioSeconds: Double? = nil
    public var totalSeconds = 0.0
    public var lmSeconds = 0.0
    public var codecSeconds = 0.0
    public var lmCalls: [Int: Int] = [:]       // rows per call -> count
    public var codecCalls: [Int: Int] = [:]
    /// Speechless takes regenerated.
    public var retries = 0
    public var realTimeFactor: Double { samples > 0 ? totalSeconds / (Double(samples) / 44_100) : 0 }
}

/// A generation ran out of frames (context / 1024-frame budget) before the model ended it: the audio is
/// truncated. Thrown after the audio produced so far has been delivered.
public struct Zonos3IncompleteError: Error, Sendable, CustomStringConvertible {
    public let segment: Int
    public let segments: Int
    public let frames: Int
    public let text: String

    public var description: String {
        let preview = text.count > 60 ? String(text.prefix(60)) + "..." : text
        return "speech truncated: segment \(segment + 1) of \(segments) used its whole \(frames)-frame budget ("
            + String(format: "%.1f", Double(frames) / 15) + " s) without reaching end-of-audio; the audio so far was "
            + "delivered, the rest of the text was not spoken (segment text: \"\(preview)\")"
    }
}

/// A segment produced no speech: every take was silent (or the text has no letters or digits to speak). Thrown
/// after the audio produced so far (the earlier segments) has been delivered; the rest of the text is not spoken.
public struct Zonos3NoSpeechError: Error, Sendable, CustomStringConvertible {
    public let segment: Int
    public let segments: Int
    /// Takes generated for the segment (0: the text has nothing speakable, nothing was generated).
    public let takes: Int
    public let text: String

    public init(segment: Int, segments: Int, takes: Int, text: String) {
        self.segment = segment
        self.segments = segments
        self.takes = takes
        self.text = text
    }

    public var description: String {
        let preview = text.count > 60 ? String(text.prefix(60)) + "..." : text
        if takes == 0 {
            return "no speech: the text \"\(preview)\" has no letters or digits to speak"
        }
        return "no speech: segment \(segment + 1) of \(segments) (\"\(preview)\") produced no speech in \(takes) "
            + "takes" + (segment > 0 ? "; the audio so far was delivered, the rest of the text was not spoken" : "")
    }
}

public actor Zonos3Engine {
    public nonisolated let config: Zonos3Config
    public nonisolated let tokenizer: Zonos3Tokenizer
    let tables: Zonos3Tables
    private let lmModel: AIModel
    private let codecModel: AIModel
    private var loaded: [String: InferenceFunction] = [:]
    private let gate = SerialGate()

    // LM state
    private var conv: NDArray
    private var gdn: NDArray
    private var kCache: NDArray
    private var vCache: NDArray
    private var maskND: NDArray
    private var pos = 0
    private let stateType: NDArray.ScalarType

    // codec state
    private var semHist: NDArray
    private var headHist: NDArray
    private var codecKV: [NDArray]
    private var codecFrames = 0

    static let stepName = "step_zonos3"
    private static let trace = ProcessInfo.processInfo.environment["ZONOS3_TRACE"] != nil

    public init(modelURL: URL) async throws {
        let cfg = try Zonos3Config.load(modelURL: modelURL)
        self.config = cfg
        self.tokenizer = try Zonos3Tokenizer(url: modelURL.appendingPathComponent(cfg.text.tokenizer))
        self.tables = try Zonos3Tables(modelURL: modelURL, config: cfg)
        let lmKind = Self.kind(env: "VOIXFUL_COMPUTE") ?? Self.defaultLM
        let codecKind = Self.kind(env: "VOIXFUL_COMPUTE_CODEC") ?? Self.defaultCodec
        do {
            if lmKind == codecKind {
                lmModel = try await Self.specialize(modelURL, lmKind)
                codecModel = lmModel
            } else {
                async let a = Self.specialize(modelURL, lmKind)
                async let b = Self.specialize(modelURL, codecKind)
                lmModel = try await a
                codecModel = try await b
            }
        } catch {
            throw ASRError.modelLoadFailed("specialize(\(modelURL.path)): \(error)")
        }
        var st: NDArray.ScalarType = .float32
        if let d = lmModel.functionDescriptor(for: Self.stepName), case .ndArray(let nd)? = d.inputDescriptor(of: "k_cache") {
            st = nd.scalarType
        }
        stateType = st
        conv = NDArray(shape: cfg.state.conv, scalarType: st)
        gdn = NDArray(shape: cfg.state.gdn, scalarType: .float32)
        kCache = NDArray(shape: cfg.state.kv, scalarType: st)
        vCache = NDArray(shape: cfg.state.kv, scalarType: st)
        maskND = NDArray(shape: [1, cfg.maxSeq], scalarType: st)
        semHist = NDArray(shape: cfg.codec.semHist, scalarType: .float32)
        headHist = NDArray(shape: cfg.codec.headHist, scalarType: .float32)
        codecKV = cfg.codec.kv.map { NDArray(shape: $0.shape, scalarType: .float32) }
    }

    // MARK: - placement

    enum Kind: String { case cpu, gpu, ane, auto }
    // Measured on M5 Pro (convert/zonos3-mini/README.md): see the placement table.
    static let defaultLM: Kind = .gpu
    static let defaultCodec: Kind = .gpu

    static func kind(env: String) -> Kind? {
        switch ProcessInfo.processInfo.environment[env]?.lowercased() {
        case "cpu": return .cpu
        case "gpu": return .gpu
        case "ane", "neuralengine", "neural-engine": return .ane
        case "auto", "default": return .auto
        default: return nil
        }
    }

    static func specialize(_ url: URL, _ k: Kind) async throws -> AIModel {
        let opts: SpecializationOptions
        switch k {
        case .cpu: opts = SpecializationOptions(preferredComputeUnitKind: .cpu)
        case .gpu: opts = SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .ane: opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .auto: opts = .default
        }
        if let cached = try AIModelCache.default.model(for: url, options: opts) { return cached }
        return try await AIModel.specialize(contentsOf: url, options: opts, cache: AIModelCache.default,
                                            cachePolicy: .persistent)
    }

    private func fn(_ name: String) throws -> InferenceFunction {
        if let f = loaded[name] { return f }
        let model = name.hasPrefix("decode_zac_") ? codecModel : lmModel
        guard let f = try model.loadFunction(named: name) else { throw ASRError.missingFunction(name) }
        loaded[name] = f
        return f
    }

    /// Load every function and run it once on zero inputs (the first run of each function pays its pipeline
    /// compile — hundreds of ms to ~2 s on the GPU), so a later request starts warm. State is reset afterwards.
    public func prewarm() async throws {
        await gate.acquire()
        do {
            try await prewarmLocked()
            await gate.release()
        } catch {
            await gate.release()
            throw error
        }
    }

    private func prewarmLocked() async throws {
        var stats = Zonos3Stats()
        resetLM()
        for T in config.prefillBlocks.sorted(by: >) + [1] {
            _ = try await runLM([Float](repeating: 0, count: T * config.dim), T: T, stats: &stats)
            resetLM()
        }
        for n in config.decodeBuckets {
            resetCodec()
            _ = try await runCodec(Array(repeating: Array(repeating: Int32(0), count: config.nCodebooks), count: n))
        }
        resetCodec()
    }

    // MARK: - text segmentation

    /// Context limit on text tokens per generation (the prompt plus 1024 frames must fit maxSeq). Not a quality
    /// limit: the text is planned one sentence per generation (`Zonos3Text.plan`); only a piece with no sentence
    /// break is hard-split to this size.
    public static let maxTextTokens = 160

    /// The generations `text` is spoken as (see `Zonos3Text.plan`).
    public nonisolated func segments(_ text: String) -> [String] {
        Zonos3Text.plan(text, maxTokens: Self.maxTextTokens) { tokenizer.encodeRaw($0).count }
    }

    /// Silence between two generations (seconds). Upstream has no in-model gap: its studio speaks a pasted script
    /// one sentence per take with 0.35 s between takes; each take here already ends on its own trailing
    /// silence, so a shorter fixed gap is added (see convert/zonos3-mini/README.md for the measurement).
    public static let interSegmentPause = 0.2

    /// Length-cap margin (generated frames) on top of what the slowest speaking rate needs.
    public static let lengthCapMarginFrames = 15

    /// Silent generated frames a take may open with before it counts as speechless (2 s; measured lead-ins of short
    /// texts run up to ~1.5 s).
    public static let leadInLimitFrames = 30

    /// Regenerations of a speechless take.
    public static let maxRetries = 2

    /// Slowest speaking rate the length cap allows for (UTF-8 bytes per second): the lowest `speaking_rate`
    /// condition edge (about 6.5: only the slowest 1/30 of the training speech is slower), halved when the request
    /// asks for that slowest bucket itself.
    public nonisolated func slowestRate(bucket: Int?) -> Double {
        let lowest = config.conditions.edges["speaking_rate"]?.first ?? 6.5
        return bucket == 0 ? lowest / 2 : lowest
    }

    /// Generated rows a segment of `text` may take before it counts as running on: the frame cap of its spoken
    /// length (`Zonos3Text.spokenBytes`) plus the n_codebooks − 1 rows the delay pattern needs to complete the
    /// last frame.
    public nonisolated func lengthCap(_ text: String, bucket: Int?) -> Int {
        Zonos3Text.frameCap(utf8Bytes: Zonos3Text.spokenBytes(text), slowestRate: slowestRate(bucket: bucket),
                            marginFrames: Self.lengthCapMarginFrames) + config.nCodebooks - 1
    }

    // MARK: - synthesis

    /// Generate and stream-decode `request`; `emit` receives final 44.1 kHz PCM chunks in order.
    public func synthesize(_ request: Zonos3Request,
                           emit: @Sendable ([Float]) async -> Void) async throws -> Zonos3Stats {
        await gate.acquire()
        do {
            let s = try await synthesizeLocked(request, emit: emit)
            await gate.release()
            return s
        } catch {
            await gate.release()
            throw error
        }
    }

    private func synthesizeLocked(_ request: Zonos3Request,
                                  emit: @Sendable ([Float]) async -> Void) async throws -> Zonos3Stats {
        guard request.voice >= 0 && request.voice < config.voices.count else {
            throw ASRError.invalidInput("voice index \(request.voice)")
        }
        var stats = Zonos3Stats()
        let t0 = CFAbsoluteTimeGetCurrent()
        let output = Zonos3OutputStage(headroomDB: config.codec.headroomDB, limitDBFS: config.codec.outputLimitDBFS)
        let dump = ProcessInfo.processInfo.environment["ZONOS3_DUMP_DIR"].map { URL(fileURLWithPath: $0) }
        var dumpRows: [Int32] = [], dumpPCM: [Float] = [], dumpArgmax: [Int32] = []
        let forced = ProcessInfo.processInfo.environment["ZONOS3_FORCE_ROWS"].flatMap { Self.readRows($0) }
        let pieces = segments(request.text)
        guard Zonos3Text.hasSpeakableContent(request.text) else {
            throw Zonos3NoSpeechError(segment: 0, segments: max(1, pieces.count), takes: 0, text: request.text)
        }
        var failure: Error? = nil
        for (si, text) in pieces.enumerated() {
            try Task.checkCancellation()
            stats.segments += 1
            // The pause before this segment goes out with its first audio (none if it produces no speech).
            var gapPending = si > 0
            let ids = tokenizer.textIDs(text)
            let layout = Zonos3Prompt.layout(
                textIDs: ids, nCodebooks: config.nCodebooks, audioPad: Int32(config.audioPadID),
                textPad: Int32(config.textPadID), conditionCount: config.conditions.names.count,
                silenceFrame: config.silenceFrame, silenceFrames: config.silencePrefillFrames)
            let conditions = try Self.conditionValues(config.conditions, speakingRateBucket: request.speakingRateBucket)
            let emb = embedPrompt(layout, voice: request.voice, conditions: conditions)
            // ZONOS3_STREAM_CODEBOOKS: early partial-frame decode of the first chunk (upstream default 1; 10 = whole
            // frames only).
            let earlyCodebooks = ProcessInfo.processInfo.environment["ZONOS3_STREAM_CODEBOOKS"].flatMap(Int.init) ?? 1
            // The length cap (silent: a run-on is cut; counted from speech onset) and the context budget (a stop
            // there truncates the take).
            var cap = lengthCap(text, bucket: request.speakingRateBucket)
            if let m = request.maxFrames { cap = min(cap, m) }
            if let forced { cap = forced.count }
            if dump != nil {
                try? FileManager.default.createDirectory(at: dump!, withIntermediateDirectories: true)
                let flat = layout.rows.flatMap { $0 }
                try? flat.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: dump!.appendingPathComponent("prompt\(si).i32"))
            }
            // A take with no speech (silent through the lead-in limit, or ended silent) is regenerated with another
            // seed, at most `maxRetries` times (upstream retries short-text run-ons the same number of times). The
            // runner holds a take's audio until the classifier has found its speech onset, so a rejected take is
            // never emitted.
            // The context must hold the prompt, the budget and the post-EOS countdown the budget does not cut.
            let budget = min(config.maxFrames, config.maxSeq - layout.rows.count - 1 - (config.nCodebooks + 1))
            let plan = Zonos3StreamPlan(nCodebooks: config.nCodebooks, pad: Int32(config.audioPadID),
                                        prefill: layout.prefillRows, hop: config.hop,
                                        firstChunk: config.codec.streamFirstChunk, chunk: config.codec.streamChunk,
                                        codebooks: max(1, min(earlyCodebooks, config.nCodebooks)))
            let segment = Zonos3SegmentState(prefillRows: Array(layout.rows.suffix(layout.prefillRows)), plan: plan,
                                             nCodebooks: config.nCodebooks, eoaID: Int32(config.eoaID),
                                             lengthCap: cap, budget: budget,
                                             classifier: forced == nil ? tables.silence : nil,
                                             leadInLimit: Self.leadInLimitFrames)
            var logits: [Float] = []
            var sampler: Zonos3Sampler? = nil
            var codecStream = makeCodecStream()
            var history: [[Int32]] = []
            let outcome = try await Zonos3SegmentRunner.run(
                segment: segment, maxRetries: Self.maxRetries, trimLeadIn: forced == nil,
                begin: { attempt in
                    resetLM()
                    resetCodec()
                    codecStream = makeCodecStream()
                    history = []
                    let tl = CFAbsoluteTimeGetCurrent()
                    logits = try await prefill(emb, rows: layout.rows.count, stats: &stats)
                    stats.lmSeconds += CFAbsoluteTimeGetCurrent() - tl
                    sampler = Zonos3Sampler(
                        params: request.sampling,
                        seed: request.seed &+ UInt64(si) &* 1_000_003 &+ UInt64(attempt) &* 7_919,
                        vocab: config.audioVocab, codebookSize: config.codebookSize, padID: config.audioPadID,
                        nCodebooks: config.nCodebooks)
                },
                nextRow: {
                    if dump != nil {
                        // per-codebook argmax (pad excluded): teacher-forced agreement between asset variants
                        let v = config.audioVocab
                        for cb in 0..<config.nCodebooks {
                            var best = 0
                            for i in 0..<(v - 1) where logits[cb * v + i] > logits[cb * v + best] { best = i }
                            dumpArgmax.append(Int32(best))
                        }
                    }
                    var codes = logits.withUnsafeBufferPointer { sampler!.sample(logits: $0.baseAddress!, history: history) }
                    if let forced {
                        // the cap stops at forced.count, but an EOA near the end runs its countdown past it: pad
                        codes = history.count < forced.count ? Array(forced[history.count].prefix(config.nCodebooks))
                            : [Int32](repeating: Int32(config.audioPadID), count: config.nCodebooks)
                    }
                    history.append(codes)
                    if dump != nil { dumpRows += codes + [Int32(config.textPadID)] }
                    return codes
                },
                advance: { codes in
                    let ts = CFAbsoluteTimeGetCurrent()
                    logits = try await step(embedRow(codes), stats: &stats)
                    stats.lmSeconds += CFAbsoluteTimeGetCurrent() - ts
                },
                decode: { frames in try await decodeFrames(frames, stream: &codecStream, stats: &stats) },
                flush: { codecStream.resampler.push(codecStream.istft.flush()) + codecStream.resampler.flush() },
                emit: { pcm in
                    if gapPending {
                        gapPending = false
                        let gap = [Float](repeating: 0, count: Int(Self.interSegmentPause * Double(config.sampleRate)))
                        stats.samples += gap.count
                        await emit(gap)
                    }
                    if stats.firstAudioSeconds == nil { stats.firstAudioSeconds = CFAbsoluteTimeGetCurrent() - t0 }
                    if dump != nil { dumpPCM += pcm }
                    stats.samples += pcm.count
                    await emit(output.apply(pcm))
                },
                onTake: { take in
                    stats.frames += take.rows
                    if take.attempt > 0 { stats.retries += 1 }
                    if Self.trace {
                        FileHandle.standardError.write(Data(
                            "[zonos3] segment \(si) take \(take.attempt): \(text.utf8.count) bytes, \(ids.count - 2) tokens, \(take.rows) frames (onset \(take.onsetFrame.map(String.init) ?? "-"), cap \(cap), budget \(budget)), stop=\(take.stop)\n".utf8))
                    }
                })
            switch outcome.stop {
            case .noSpeech:
                failure = Zonos3NoSpeechError(segment: si, segments: pieces.count, takes: outcome.takes.count, text: text)
            case .budget where forced == nil:
                failure = Zonos3IncompleteError(segment: si, segments: pieces.count,
                                                frames: outcome.takes.last!.rows, text: text)
            default:
                break
            }
            if failure != nil { break }
        }
        stats.totalSeconds = CFAbsoluteTimeGetCurrent() - t0
        if let dump {
            try? FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
            try? dumpRows.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: dump.appendingPathComponent("rows.i32"))
            try? dumpPCM.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: dump.appendingPathComponent("pcm_raw.f32"))
            try? dumpArgmax.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: dump.appendingPathComponent("argmax.i32"))
        }
        if Self.trace {
            let line = String(format: "[zonos3] segments=%d frames=%d audio=%.2fs total=%.2fs ttfa=%.3fs rtf=%.3f lm=%.2fs codec=%.2fs lm_calls=%@ codec_calls=%@\n",
                              stats.segments, stats.frames, Double(stats.samples) / 44_100, stats.totalSeconds,
                              stats.firstAudioSeconds ?? -1, stats.realTimeFactor, stats.lmSeconds, stats.codecSeconds,
                              String(describing: stats.lmCalls.sorted { $0.key > $1.key }) as NSString,
                              String(describing: stats.codecCalls.sorted { $0.key > $1.key }) as NSString)
            FileHandle.standardError.write(Data(line.utf8))
        }
        if let failure { throw failure }
        return stats
    }

    /// The condition rows' bucket values: every condition "unknown" (its bucket count) except a requested
    /// speaking-rate bucket, which must be in range.
    public static func conditionValues(_ c: Zonos3Config.Conditions, speakingRateBucket: Int?) throws -> [Int] {
        var values = c.bucketCounts
        if let r = speakingRateBucket {
            guard let i = c.names.firstIndex(of: "speaking_rate") else {
                throw ASRError.invalidInput("this asset has no speaking_rate condition")
            }
            guard r >= 0 && r < c.bucketCounts[i] else {
                throw ASRError.invalidInput("speaking-rate bucket \(r) is out of range 0...\(c.bucketCounts[i] - 1)")
            }
            values[i] = r
        }
        return values
    }

    static func readRows(_ path: String) -> [[Int32]]? {
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        let flat = d.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
        return stride(from: 0, to: flat.count, by: 11).map { Array(flat[$0..<min($0 + 11, flat.count)]) }
    }

    // MARK: - embeddings

    private func embedPrompt(_ layout: Zonos3Prompt.Layout, voice: Int, conditions: [Int]) -> [Float] {
        let dim = config.dim
        var x = [Float](repeating: 0, count: layout.rows.count * dim)
        x.withUnsafeMutableBufferPointer { buf in
            for (r, row) in layout.rows.enumerated() {
                let dst = buf.baseAddress! + r * dim
                if r == layout.speakerRow {
                    tables.voiceRows[voice].withUnsafeBufferPointer { dst.update(from: $0.baseAddress!, count: dim) }
                } else if r >= layout.conditionStart && r < layout.conditionStart + layout.conditionCount {
                    let i = r - layout.conditionStart
                    tables.copy("cond\(i)", row: conditions[i], into: dst)
                } else {
                    sumRow(row, into: dst)
                }
            }
        }
        return x
    }

    private func sumRow(_ row: [Int32], into dst: UnsafeMutablePointer<Float>) {
        for cb in 0..<config.nCodebooks { tables.add("audio\(cb)", row: Int(row[cb]), into: dst) }
        tables.add("text", row: Int(row[config.nCodebooks]), into: dst)
    }

    private func embedRow(_ codes: [Int32]) -> [Float] {
        var x = [Float](repeating: 0, count: config.dim)
        x.withUnsafeMutableBufferPointer { sumRow(codes + [Int32(config.textPadID)], into: $0.baseAddress!) }
        return x
    }

    // MARK: - LM

    private func resetLM() {
        Self.zero(&conv)
        Self.zero(&gdn)
        Self.zero(&kCache)
        Self.zero(&vCache)
        pos = 0
    }

    private func prefill(_ emb: [Float], rows: Int, stats: inout Zonos3Stats) async throws -> [Float] {
        var i = 0
        var logits: [Float] = []
        let blocks = config.prefillBlocks.sorted(by: >)
        while i < rows {
            let left = rows - i
            let T = blocks.first(where: { $0 <= left }) ?? 1
            logits = try await runLM(Array(emb[(i * config.dim)..<((i + T) * config.dim)]), T: T, stats: &stats)
            i += T
        }
        return logits
    }

    private func step(_ emb: [Float], stats: inout Zonos3Stats) async throws -> [Float] {
        try await runLM(emb, T: 1, stats: &stats)
    }

    private func runLM(_ emb: [Float], T: Int, stats: inout Zonos3Stats) async throws -> [Float] {
        guard pos + T <= config.maxSeq else { throw ASRError.invalidInput("context full (\(pos) + \(T))") }
        let name = T == 1 ? Self.stepName : "prefill_zonos3_\(T)"
        let f = try fn(name)
        let half = config.ropeTheta
        // RoPE rows (float64 on the host) and the cache mask (rows < pos visible)
        var cosA = [Float](repeating: 0, count: T * 16), sinA = cosA
        for t in 0..<T {
            for i in 0..<16 {
                let freq = pow(half, -Double(2 * i) / 32)
                let ang = Double(pos + t) * freq
                cosA[t * 16 + i] = Float(cos(ang))
                sinA[t * 16 + i] = Float(sin(ang))
            }
        }
        let neg = Float(config.maskNeg)
        let p = pos, maxSeq = config.maxSeq
        Self.fill(&maskND, count: maxSeq) { $0 < p ? 0 : neg }
        let inputs: [String: NDArray] = [
            "emb": Self.make(emb, shape: [T, config.dim], type: stateType),
            "rope_cos": Self.make(cosA, shape: [T, 16], type: stateType),
            "rope_sin": Self.make(sinA, shape: [T, 16], type: stateType),
            "cache_mask": maskND, "conv_state": conv, "gdn_state": gdn, "k_cache": kCache, "v_cache": vCache,
        ]
        var out = try await f.run(inputs: inputs)
        guard let logits = out.remove("logits")?.ndArray, let c = out.remove("conv_state_out")?.ndArray,
              let g = out.remove("gdn_state_out")?.ndArray, let kn = out.remove("k_new")?.ndArray,
              let vn = out.remove("v_new")?.ndArray else { throw ASRError.missingOutput("\(name) outputs") }
        Self.copy(c, into: &conv)
        Self.copy(g, into: &gdn)
        Self.writeRows(kn, into: &kCache, at: pos, rows: T)
        Self.writeRows(vn, into: &vCache, at: pos, rows: T)
        pos += T
        stats.lmCalls[T, default: 0] += 1
        return Self.floats(logits)
    }

    // MARK: - codec

    struct CodecStream {
        var istft: Zonos3IstftStream
        var resampler: Zonos3Resampler
    }

    private func makeCodecStream() -> CodecStream {
        let c = config.codec
        return CodecStream(
            istft: Zonos3IstftStream(nFFTs: c.nFFTs, hop: c.headHop, mixer: tables.mixer, maxLogMag: Float(c.maxLogMagnitude)),
            resampler: Zonos3Resampler(kernel: tables.resamplerKernel, orig: c.resampler.orig, new: c.resampler.new,
                                       width: c.resampler.width))
    }

    private func resetCodec() {
        Self.zero(&semHist)
        Self.zero(&headHist)
        for i in codecKV.indices { Self.zero(&codecKV[i]) }
        codecFrames = 0
    }

    /// Decode code frames through decode_zac_<n> buckets (largest first) + the host stream.
    private func decodeFrames(_ codes: [[Int32]], stream: inout CodecStream,
                              stats: inout Zonos3Stats) async throws -> [Float] {
        let t0 = CFAbsoluteTimeGetCurrent()
        var out: [Float] = []
        var i = 0
        let buckets = config.decodeBuckets.sorted(by: >)
        while i < codes.count {
            let n = buckets.first(where: { $0 <= codes.count - i }) ?? 1
            let chunk = Array(codes[i..<(i + n)])
            let (y0, y1, cols) = try await runCodec(chunk)
            let head = stream.istft.push(y0, y1, cols: cols)
            out += stream.resampler.push(head)
            stats.codecCalls[n, default: 0] += 1
            i += n
        }
        stats.codecSeconds += CFAbsoluteTimeGetCurrent() - t0
        return out
    }

    private func runCodec(_ codes: [[Int32]]) async throws -> ([Float], [Float], Int) {
        let n = codes.count
        let f = try fn("decode_zac_\(n)")
        var codesND = NDArray(shape: [n, config.nCodebooks], scalarType: .int32)
        var mv = codesND.mutableView(as: Int32.self)
        mv.withUnsafeMutablePointer { p, _, _ in
            for r in 0..<n { for c in 0..<config.nCodebooks { p[r * config.nCodebooks + c] = codes[r][c] } }
        }
        var framesND = NDArray(shape: [1], scalarType: .int32)
        framesND.setInt32(at: 0, to: Int32(codecFrames))
        var inputs: [String: NDArray] = ["codes": codesND, "frames": framesND, "sem_hist": semHist,
                                         "head_hist": headHist]
        for (i, kv) in codecKV.enumerated() { inputs["kv\(i)"] = kv }
        var out = try await f.run(inputs: inputs)
        guard let y0 = out.remove("y0")?.ndArray, let y1 = out.remove("y1")?.ndArray,
              let sh = out.remove("sem_hist_out")?.ndArray, let hh = out.remove("head_hist_out")?.ndArray
        else { throw ASRError.missingOutput("decode_zac_\(n) outputs") }
        Self.copy(sh, into: &semHist)
        Self.copy(hh, into: &headHist)
        for i in codecKV.indices {
            guard let kv = out.remove("kv\(i)_out")?.ndArray else { throw ASRError.missingOutput("kv\(i)_out") }
            Self.copy(kv, into: &codecKV[i])
        }
        codecFrames += n
        return (Self.floats(y0), Self.floats(y1), n * config.codec.headFramesPerCode)
    }

    // MARK: - NDArray plumbing

    static func make(_ v: [Float], shape: [Int], type: NDArray.ScalarType) -> NDArray {
        var a = NDArray(shape: shape, scalarType: type)
        if type == .float16 {
            var mv = a.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { p, _, _ in for i in 0..<v.count { p[i] = Float16(v[i]) } }
        } else {
            var mv = a.mutableView(as: Float.self)
            mv.withUnsafeMutablePointer { p, _, _ in v.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: v.count) } }
        }
        return a
    }

    static func fill(_ a: inout NDArray, count: Int, _ value: (Int) -> Float) {
        if a.scalarType == .float16 {
            var mv = a.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { p, _, _ in for i in 0..<count { p[i] = Float16(value(i)) } }
        } else {
            var mv = a.mutableView(as: Float.self)
            mv.withUnsafeMutablePointer { p, _, _ in for i in 0..<count { p[i] = value(i) } }
        }
    }

    static func zero(_ a: inout NDArray) {
        if a.scalarType == .float16 { a.zeroFloat16() } else { a.zeroFloat32() }
    }

    static func spanArray(_ s: borrowing Span<Int>) -> [Int] {
        var a: [Int] = []
        for i in 0..<s.count { a.append(s[i]) }
        return a
    }

    /// Element-wise copy of `src` (any strides, same shape, fp32/fp16) into the contiguous `dst`.
    static func copy(_ src: NDArray, into dst: inout NDArray) {
        let shape = dst.shape
        let count = shape.reduce(1, *)
        let srcType = src.scalarType, dstType = dst.scalarType
        func walk(_ strides: [Int], _ body: (Int, Int) -> Void) {
            // flat contiguous index -> strided offset
            var idx = [Int](repeating: 0, count: shape.count)
            for flat in 0..<count {
                var off = 0
                for d in 0..<shape.count { off += idx[d] * strides[d] }
                body(flat, off)
                var d = shape.count - 1
                while d >= 0 { idx[d] += 1; if idx[d] < shape[d] { break }; idx[d] = 0; d -= 1 }
            }
        }
        func contiguous(_ strides: [Int]) -> Bool {
            var expect = 1
            for d in stride(from: shape.count - 1, through: 0, by: -1) {
                if shape[d] > 1 && strides[d] != expect { return false }
                expect *= shape[d]
            }
            return true
        }
        if srcType == .float32 && dstType == .float32 {
            var mv = dst.mutableView(as: Float.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float.self).withUnsafePointer { s, _, st in
                    let strides = spanArray(st)
                    if contiguous(strides) { d.update(from: s, count: count) } else { walk(strides) { d[$0] = s[$1] } }
                }
            }
        } else if srcType == .float16 && dstType == .float16 {
            var mv = dst.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float16.self).withUnsafePointer { s, _, st in
                    let strides = spanArray(st)
                    if contiguous(strides) { d.update(from: s, count: count) } else { walk(strides) { d[$0] = s[$1] } }
                }
            }
        } else if srcType == .float16 {
            var mv = dst.mutableView(as: Float.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float16.self).withUnsafePointer { s, _, st in walk(spanArray(st)) { d[$0] = Float(s[$1]) } }
            }
        } else {
            var mv = dst.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float.self).withUnsafePointer { s, _, st in walk(spanArray(st)) { d[$0] = Float16(s[$1]) } }
            }
        }
    }

    /// Write `rows` new K/V rows [L, T, H, D] into the cache [L, maxSeq, H, D] at row `at`.
    static func writeRows(_ src: NDArray, into dst: inout NDArray, at: Int, rows: Int) {
        let ds = dst.shape   // [L, S, H, D]
        let L = ds[0], S = ds[1], inner = ds[2] * ds[3]
        if dst.scalarType == .float32 {
            var mv = dst.mutableView(as: Float.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float.self).withUnsafePointer { s, sh, st in
                    let s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], H = sh[2], D = sh[3]
                    for l in 0..<L { for t in 0..<rows { for h in 0..<H { for e in 0..<D {
                        d[(l * S + at + t) * inner + h * D + e] = s[l * s0 + t * s1 + h * s2 + e * s3]
                    } } } }
                }
            }
        } else {
            var mv = dst.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                src.view(as: Float16.self).withUnsafePointer { s, sh, st in
                    let s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3], H = sh[2], D = sh[3]
                    for l in 0..<L { for t in 0..<rows { for h in 0..<H { for e in 0..<D {
                        d[(l * S + at + t) * inner + h * D + e] = s[l * s0 + t * s1 + h * s2 + e * s3]
                    } } } }
                }
            }
        }
    }

    /// A row-major [Float] copy of a 2-D (or flattenable) fp32/fp16 output.
    static func floats(_ a: NDArray) -> [Float] {
        let shape = a.shape
        let count = shape.reduce(1, *)
        var out = [Float](repeating: 0, count: count)
        var tmp = NDArray(shape: shape, scalarType: .float32)
        copy(a, into: &tmp)
        tmp.view(as: Float.self).withUnsafePointer { p, _, _ in
            out.withUnsafeMutableBufferPointer { $0.baseAddress!.update(from: p, count: count) }
        }
        return out
    }
}
