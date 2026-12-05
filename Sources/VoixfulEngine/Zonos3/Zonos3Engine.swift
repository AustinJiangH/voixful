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
    public var realTimeFactor: Double { samples > 0 ? totalSeconds / (Double(samples) / 44_100) : 0 }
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

    /// Text tokens per generation (the prompt plus 1024 frames must fit maxSeq; long text is split into
    /// sentence groups, each its own generation).
    public static let maxTextTokens = 160

    public nonisolated func segments(_ text: String) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if tokenizer.encodeRaw(trimmed).count <= Self.maxTextTokens { return [trimmed] }
        var sentences: [String] = []
        trimmed.enumerateSubstrings(in: trimmed.startIndex..., options: .bySentences) { s, _, _, _ in
            if let s = s?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty { sentences.append(s) }
        }
        var out: [String] = []
        var cur = ""
        for s in sentences {
            let candidate = cur.isEmpty ? s : cur + " " + s
            if tokenizer.encodeRaw(candidate).count <= Self.maxTextTokens {
                cur = candidate
            } else {
                if !cur.isEmpty { out.append(cur) }
                if tokenizer.encodeRaw(s).count <= Self.maxTextTokens {
                    cur = s
                } else {
                    // a single over-long sentence: split on words
                    var piece = ""
                    for w in s.split(separator: " ") {
                        let c = piece.isEmpty ? String(w) : piece + " " + w
                        if tokenizer.encodeRaw(c).count > Self.maxTextTokens && !piece.isEmpty {
                            out.append(piece)
                            piece = String(w)
                        } else { piece = c }
                    }
                    cur = piece
                }
            }
        }
        if !cur.isEmpty { out.append(cur) }
        return out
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
        for (si, text) in segments(request.text).enumerated() {
            try Task.checkCancellation()
            stats.segments += 1
            let ids = tokenizer.textIDs(text)
            let layout = Zonos3Prompt.layout(
                textIDs: ids, nCodebooks: config.nCodebooks, audioPad: Int32(config.audioPadID),
                textPad: Int32(config.textPadID), conditionCount: config.conditions.names.count,
                silenceFrame: config.silenceFrame, silenceFrames: config.silencePrefillFrames)
            var conditions = config.conditions.bucketCounts      // all unknown
            if let r = request.speakingRateBucket, let ri = config.conditions.names.firstIndex(of: "speaking_rate") {
                conditions[ri] = max(0, min(r, config.conditions.bucketCounts[ri]))
            }
            let emb = embedPrompt(layout, voice: request.voice, conditions: conditions)
            resetLM()
            resetCodec()
            let tl = CFAbsoluteTimeGetCurrent()
            var logits = try await prefill(emb, rows: layout.rows.count, stats: &stats)
            stats.lmSeconds += CFAbsoluteTimeGetCurrent() - tl
            let budget = min(request.maxFrames ?? config.maxFrames, config.maxFrames, config.maxSeq - pos - 1)
            var sampler = Zonos3Sampler(params: request.sampling, seed: request.seed &+ UInt64(si) &* 1_000_003,
                                        vocab: config.audioVocab, codebookSize: config.codebookSize,
                                        padID: config.audioPadID, nCodebooks: config.nCodebooks)
            // ZONOS3_STREAM_CODEBOOKS: early partial-frame decode of the first chunk (upstream default 1; 10 = whole
            // frames only).
            let earlyCodebooks = ProcessInfo.processInfo.environment["ZONOS3_STREAM_CODEBOOKS"].flatMap(Int.init) ?? 1
            var plan = Zonos3StreamPlan(nCodebooks: config.nCodebooks, pad: Int32(config.audioPadID),
                                        prefill: layout.prefillRows, hop: config.hop,
                                        firstChunk: config.codec.streamFirstChunk, chunk: config.codec.streamChunk,
                                        codebooks: max(1, min(earlyCodebooks, config.nCodebooks)))
            if let dump {
                try? FileManager.default.createDirectory(at: dump, withIntermediateDirectories: true)
                let flat = layout.rows.flatMap { $0 }
                try? flat.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: dump.appendingPathComponent("prompt\(si).i32"))
            }
            var codecStream = makeCodecStream()
            var buffer: [[Int32]] = layout.rows.suffix(layout.prefillRows).map { Array($0.prefix(config.nCodebooks)) }
            var history: [[Int32]] = []
            var eosFrame = -1, countdown = -1
            while true {
                try Task.checkCancellation()
                if dump != nil {
                    // per-codebook argmax (pad excluded): teacher-forced agreement between asset variants
                    let v = config.audioVocab
                    for cb in 0..<config.nCodebooks {
                        var best = 0
                        for i in 0..<(v - 1) where logits[cb * v + i] > logits[cb * v + best] { best = i }
                        dumpArgmax.append(Int32(best))
                    }
                }
                var codes = logits.withUnsafeBufferPointer { sampler.sample(logits: $0.baseAddress!, history: history) }
                if let forced {
                    guard history.count < forced.count else { break }
                    codes = Array(forced[history.count].prefix(config.nCodebooks))
                }
                let total = history.count
                history.append(codes)
                buffer.append(codes)
                if dump != nil { dumpRows += codes + [Int32(config.textPadID)] }
                var finished = history.count >= budget
                if eosFrame < 0, let maxCol = codes.indices.filter({ codes[$0] == Int32(config.eoaID) }).max() {
                    eosFrame = max(0, total - maxCol)
                    countdown = config.nCodebooks + 1
                }
                if countdown > 0 {
                    countdown -= 1
                    if countdown == 0 { finished = true }
                }
                if forced != nil { finished = history.count >= forced!.count }
                plan.observe(row: codes, bufferCount: buffer.count, eosFrame: eosFrame >= 0 ? eosFrame : nil)
                if !finished, let chunk = plan.next(buffer) {
                    let pcm = try await decodeFrames(chunk.codes, stream: &codecStream, stats: &stats)
                    let outPCM = plan.out(pcm)
                    if !outPCM.isEmpty {
                        if stats.firstAudioSeconds == nil { stats.firstAudioSeconds = CFAbsoluteTimeGetCurrent() - t0 }
                        if dump != nil { dumpPCM += outPCM }
                        stats.samples += outPCM.count
                        await emit(output.apply(outPCM))
                    }
                }
                if finished { break }
                let ts = CFAbsoluteTimeGetCurrent()
                logits = try await step(embedRow(codes), stats: &stats)
                stats.lmSeconds += CFAbsoluteTimeGetCurrent() - ts
            }
            stats.frames += history.count
            // end of stream: the rest of the frames, then the stream's flush
            var tail: [Float] = []
            if let chunk = plan.finish(buffer) {
                tail = plan.out(try await decodeFrames(chunk.codes, stream: &codecStream, stats: &stats))
            }
            let flushed = codecStream.istft.flush()
            tail += plan.out(plan.flushCap(codecStream.resampler.push(flushed) + codecStream.resampler.flush()))
            if !tail.isEmpty {
                if stats.firstAudioSeconds == nil { stats.firstAudioSeconds = CFAbsoluteTimeGetCurrent() - t0 }
                if dump != nil { dumpPCM += tail }
                stats.samples += tail.count
                await emit(output.apply(tail))
            }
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
        return stats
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
