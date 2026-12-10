// Granite Speech 5.0 2B engine — IBM SALM: block-attention conformer encoder +
// windowed Q-Former projector + dense Granite LLM (granite-4.0-1b-base).
//
// Transcription: raw audio -> encode_<F> (mel front-end + encoder + projector,
// all in-graph) -> [pre ; audio ; post] prompt embeds -> prefill_g5_<L> ->
// step_granite5 greedy loop -> host byte-level BPE detokenize. The prompt is the
// model card's punctuated-ASR instruction in the Granite chat template
// ("USER: <|audio|>transcribe the speech with proper punctuation and
// capitalization.\n ASSISTANT:"); the language is auto-detected.
//
// encode_<F> takes raw 16 kHz audio padded to the window plus its real sample
// count; the count drives an in-graph padding mask (attention keys, depthwise
// conv input, projector input) so a padded window matches the unpadded HF
// forward on every real frame. The host writes torch.stft's reflect tail right
// after the real samples and splices only the real ceil(n_enc/15)*3 audio rows.
//
// KV caches are engine-owned NDArrays passed as function states to every step;
// the functional prefill returns caches as plain outputs and the host loads them
// once per pass (the Canary / Qwen3-ASR decode pattern). Detection keys this
// backend on the distinctive `step_granite5` function name; `granite5.json` +
// `tokens.json` are bundled inside the asset.

import CoreAI
import Foundation

public actor Granite5Engine {
    private let model: AIModel                        // encoder instance
    private let decodeModel: AIModel                  // LLM instance (see init)
    private let detokenizer: GraniteBPEDetokenizer
    private var loaded: [String: InferenceFunction] = [:]
    private var pending: [String: Task<InferenceFunction?, Never>] = [:]

    struct Window {
        let frames: Int          // encoder input frames (50 Hz)
        let samples: Int         // frames × 320
        let audioRows: Int       // projector rows for a FULL window
        let prefillBucket: Int
        var encodeName: String { "encode_\(frames)" }
        var prefillName: String { "prefill_g5_\(prefillBucket)" }
        /// v2 assets: prefill + the whole greedy decode as one in-graph loop.
        var decodeLoopName: String { "decode_g5_\(frames)" }
    }

    private let windows: [Window]   // ascending
    private let eosId: Int32
    private let maxSeq: Int
    private let embedN: Int
    private let asrPre: [Int32], asrPost: [Int32]
    private let hidden: Int
    private let numLayers: Int
    private let kvHeads: Int
    private let headDim: Int

    static let stepName = "step_granite5"
    /// v2 assets (`granite5.json` "graph": "v2"): `encode_<F>` + `decode_g5_<F>`, no
    /// step function and no host-side KV caches.
    private let isV2: Bool
    /// Function names in the asset (v2: which windows carry their own decode loop).
    private let available: Set<String>
    /// torch.stft center padding (n_fft/2) — the reflect tail the host writes.
    static let reflectTail = 256
    static let hop = 160

    /// Decode cap per pass (the loop also stops at EOS or maxSeq). Read from
    /// granite5.json `max_new_tokens` (the same constant the converter's parity
    /// check uses); assets that predate the key get the converter's default.
    static let defaultMaxDecodeTokens = 360
    private let maxDecodeTokens: Int

    /// Samples in the standard converter's largest window (1800 encoder frames
    /// × 320 samples = 36 s); the fallback when granite5.json lists none.
    static let defaultLargestWindowSamples = 1800 * 320

    /// Largest single-pass audio: the biggest window minus the reflect tail.
    public nonisolated var maxAudioSamples: Int {
        (windows.last?.samples ?? Self.defaultLargestWindowSamples) - Self.reflectTail
    }

    private var kCache: NDArray
    private var vCache: NDArray
    private let kvScalarType: NDArray.ScalarType

    private static let trace = ProcessInfo.processInfo.environment["GRANITE5_TRACE"] != nil
    private var lastPrefillMs: Double = 0

    public init(modelURL: URL, piecesURL: URL) async throws {
        _ = piecesURL  // self-contained: granite5.json + tokens.json in the asset
        let manifestURL = modelURL.appendingPathComponent("granite5.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (m["format"] as? Int) == 1,
              let eos = m["eos_id"] as? Int,
              let maxSeq = m["max_seq"] as? Int,
              let embedN = m["embed_n"] as? Int,
              let hidden = m["hidden"] as? Int,
              let numLayers = m["num_layers"] as? Int,
              let kvHeads = m["kv_heads"] as? Int,
              let headDim = m["head_dim"] as? Int,
              let asrPre = m["asr_pre_ids"] as? [Int],
              let asrPost = m["asr_post_ids"] as? [Int],
              let windowList = m["windows"] as? [[String: Any]]
        else {
            throw ASRError.modelLoadFailed("missing/malformed granite5.json in \(modelURL.path)")
        }
        self.isV2 = (m["graph"] as? String) == "v2"
        self.available = (try? ModelBackend.assetFunctions(modelURL: modelURL).names) ?? []
        self.eosId = Int32(eos)
        self.maxSeq = maxSeq
        self.maxDecodeTokens = (m["max_new_tokens"] as? Int) ?? Self.defaultMaxDecodeTokens
        self.embedN = embedN
        self.hidden = hidden
        self.numLayers = numLayers
        self.kvHeads = kvHeads
        self.headDim = headDim
        self.asrPre = asrPre.map(Int32.init)
        self.asrPost = asrPost.map(Int32.init)
        self.windows = windowList.compactMap { w in
            guard let f = w["frames"] as? Int, let s = w["samples"] as? Int,
                  let a = w["audio_rows"] as? Int, let b = w["prefill_bucket"] as? Int
            else { return nil }
            return Window(frames: f, samples: s, audioRows: a, prefillBucket: b)
        }.sorted { $0.frames < $1.frames }
        guard !windows.isEmpty else { throw ASRError.modelLoadFailed("granite5.json has no windows") }
        self.detokenizer = try GraniteBPEDetokenizer(
            tokensURL: modelURL.appendingPathComponent("tokens.json"))

        // Two specialized instances of the SAME asset so the encoder and the LLM
        // can land on different compute units (Core AI has no per-function
        // placement API). Defaults chosen by measurement — see
        // convert/granite-speech-5/README.md. Coalesces to one instance when both
        // resolve to the same unit.
        // v2 assets are built for the GPU (fp16 int8-b32 graphs, in-graph decode loop):
        // both functions default to it; the VOIXFUL_COMPUTE[_DECODE] overrides still apply.
        let env = ProcessInfo.processInfo.environment
        let encKind = isV2 ? (Self.kind(from: env["VOIXFUL_COMPUTE"]) ?? .gpu) : Self.encodeComputeKind
        let decKind = isV2
            ? (Self.kind(from: env["VOIXFUL_COMPUTE_DECODE"]) ?? Self.kind(from: env["VOIXFUL_COMPUTE"]) ?? .gpu)
            : Self.decodeComputeKind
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

        var graphKV: NDArray.ScalarType? = nil
        if isV2 {
            // the loop carries its own cache; keep the (unused) arrays minimal
            self.kvScalarType = .float16
            self.kCache = NDArray(shape: [1], scalarType: .float16)
            self.vCache = NDArray(shape: [1], scalarType: .float16)
            return
        }
        if let desc = decModel.functionDescriptor(for: Self.stepName),
           case .ndArray(let nd)? = desc.stateDescriptor(of: "k_cache") {
            graphKV = nd.scalarType
        }
        let kvType: NDArray.ScalarType =
            graphKV.map { $0 == .float16 ? .float16 : .float32 }
            ?? ((m["kv_dtype"] as? String) == "float16" ? .float16 : .float32)
        self.kvScalarType = kvType
        self.kCache = NDArray(shape: [numLayers, 1, kvHeads, maxSeq, headDim], scalarType: kvType)
        self.vCache = NDArray(shape: [numLayers, 1, kvHeads, maxSeq, headDim], scalarType: kvType)
        if kvType == .float16 {
            self.kCache.zeroFloat16()
            self.vCache.zeroFloat16()
        } else {
            self.kCache.zeroFloat32()
            self.vCache.zeroFloat32()
        }
    }

    // MARK: - Geometry (pure; unit-testable)

    /// Encoder frames HF's feature extractor yields for `samples` real samples:
    /// (samples/hop + 1) mel frames, odd last one dropped, stacked in pairs.
    static func encoderFrames(samples: Int) -> Int { (samples / hop + 1) / 2 }

    /// Projector rows (LLM audio tokens) for `encFrames` encoder frames:
    /// ceil(encFrames / 15) windows × 3 queries.
    static func audioRows(encFrames: Int) -> Int { ((encFrames + 14) / 15) * 3 }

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
    /// LLM placement. `VOIXFUL_COMPUTE_DECODE` overrides; else follows
    /// `VOIXFUL_COMPUTE` when set; else the measured default.
    private static var decodeComputeKind: ComputeKind {
        if let d = kind(from: ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE_DECODE"]) { return d }
        if let c = kind(from: ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE"]) { return c }
        return defaultDecodeKind
    }
    // Measured (M5 Pro, palette4 encoder / palette6 LLM): the encoder on the
    // ANE produced transcripts identical to the CPU encoder on all five test
    // clips (en fixture, en+fr 25 s upstream sample, de/es/ja) while running
    // ~3-5x faster (125 ms vs 392 ms @5.5 s; 1.1 s vs 6.1 s @25 s) — unlike
    // Qwen3-ASR, whose audio tower flips argmax in fp16. Both on the ANE also
    // means ONE specialization (half the cold-start + memory of a split).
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

    /// The window whose `decode_g5_<F>` decodes `window` (itself, or the largest one with a loop).
    private func decodeWindow(for window: Window) -> Window {
        available.contains(window.decodeLoopName) ? window
            : (windows.last(where: { available.contains($0.decodeLoopName) }) ?? window)
    }

    public func prewarm() {
        guard ProcessInfo.processInfo.environment["VOIXFUL_PREWARM"] != "0" else { return }
        guard let smallest = windows.first else { return }
        let names = isV2 ? [smallest.encodeName, decodeWindow(for: smallest).decodeLoopName]
            : [smallest.encodeName, smallest.prefillName, Self.stepName, "embed_\(embedN)"]
        let encModel = self.model, decModel = self.decodeModel
        for name in names where loaded[name] == nil && pending[name] == nil {
            let target = name.hasPrefix("encode_") ? encModel : decModel
            pending[name] = Task.detached(priority: .userInitiated) {  // on the path to the next pass (utility is I/O-throttled in a background host)
                (try? target.loadFunction(named: name)) ?? nil
            }
        }
    }

    // MARK: - Transcribe

    /// One transcription at a time: the K/V caches live on the actor, and actor
    /// reentrancy would otherwise let an overlapping call (e.g. a live-mic
    /// refresh still draining when finalize starts) overwrite them mid-decode.
    private let transcribeGate = SerialGate()

    public func transcribe(audio: [Float]) async throws -> Transcript {
        try await transcribeGate.withLock { try await transcribeLocked(audio: audio) }
    }

    private func transcribeLocked(audio: [Float]) async throws -> Transcript {
        let t0 = CFAbsoluteTimeGetCurrent()
        let tail = Self.reflectTail
        // Smallest window whose real samples + reflect tail fit.
        let window = windows.first(where: { audio.count + tail <= $0.samples })
            ?? windows[windows.count - 1]
        let used = min(audio.count, window.samples - tail)
        // A clip too short to yield one projector row (< ~0.1 s, e.g. a tiny
        // LongForm tail) would give the LLM a prompt with no audio at all, and it
        // may then invent text. Return empty instead.
        let rows = min(Self.audioRows(encFrames: Self.encoderFrames(samples: used)),
                       window.audioRows)
        guard used > 1, rows > 0 else {
            return Transcript(text: "", segments: [], language: nil)
        }

        var audioND = NDArray(shape: [1, window.samples], scalarType: .float32)
        var audioMV = audioND.mutableView(as: Float.self)
        audioMV.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: window.samples)
            audio.withUnsafeBufferPointer { src in
                ptr.update(from: src.baseAddress!, count: used)
            }
            // torch.stft(center=True) reflect tail: x[S+k] = x[S-2-k].
            for k in 0..<min(tail, used - 1) { ptr[used + k] = audio[used - 2 - k] }
        }
        var lengthND = NDArray(shape: [1], scalarType: .int32)
        lengthND.setInt32(at: 0, to: Int32(used))

        let encode = try await fn(window.encodeName)
        let tLoad = CFAbsoluteTimeGetCurrent()
        try Task.checkCancellation()   // superseded during mel: skip the (uninterruptible) encode
        var encOut = try await encode.run(
            inputs: ["audio": audioND, "length": lengthND],
            states: InferenceFunction.MutableViews())
        guard let audioEmbeds = encOut.remove("audio_embeds")?.ndArray else {
            throw ASRError.missingOutput("audio_embeds")
        }
        let tEnc = CFAbsoluteTimeGetCurrent()
        // A superseded pass (cancelled while encoding) stops here instead of
        // decoding and holding the gate in front of the pass that replaced it.
        try Task.checkCancellation()

        let ids: [Int32]
        if isV2 {
            ids = try await decodeLoop(window: window, audioEmbeds: audioEmbeds, rows: rows)
        } else {
        let preE = try await embedIDs(asrPre)
        let postE = try await embedIDs(asrPost)
        ids = try await decode(
            prefillName: window.prefillName, bucket: window.prefillBucket,
            segments: [.host(preE), .device(audioEmbeds, rows: rows), .host(postE)],
            maxNew: maxDecodeTokens)
        }
        let tDec = CFAbsoluteTimeGetCurrent()
        let text = detokenizer.decode(ids)

        if Self.trace {
            let line = String(
                format: "[granite5/timing] audio=%.1fs window=%d rows=%d | load=%.0fms encode=%.0fms "
                    + "decode=%.0fms (prefill %.0fms + %d steps, %.1f ms/step)\n",
                Double(audio.count) / 16_000, window.frames, rows,
                (tLoad - t0) * 1000, (tEnc - tLoad) * 1000, (tDec - tEnc) * 1000, lastPrefillMs, ids.count,
                ids.isEmpty ? 0 : ((tDec - tEnc) * 1000 - lastPrefillMs) / Double(ids.count))
            FileHandle.standardError.write(Data(line.utf8))
        }
        return Transcript(text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                          segments: [], language: nil)
    }

    // MARK: - Decode plumbing

    private enum Segment {
        case host([Float])                    // flat [n, hidden] floats
        case device(NDArray, rows: Int)       // embeds NDArray, first `rows` rows
    }

    /// Embed token ids via embed_<N> (padded, sliced) -> flat [n*hidden] floats.
    private func embedIDs(_ ids: [Int32]) async throws -> [Float] {
        guard !ids.isEmpty else { return [] }
        precondition(ids.count <= embedN, "id run \(ids.count) > embed bucket \(embedN)")
        let hidden = self.hidden
        var idsND = NDArray(shape: [1, embedN], scalarType: .int32)
        var mv = idsND.mutableView(as: Int32.self)
        mv.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: embedN)
            for (i, t) in ids.enumerated() { ptr[i] = t }
        }
        let embed = try await fn("embed_\(embedN)")
        var out = try await embed.run(inputs: ["ids": idsND], states: InferenceFunction.MutableViews())
        guard let e = out.remove("embeds")?.ndArray else { throw ASRError.missingOutput("embeds") }
        var flat = [Float](repeating: 0, count: ids.count * hidden)
        Self.copyRows(e, rows: ids.count, hidden: hidden, into: &flat, at: 0)
        return flat
    }

    /// Strided row copy of a [1, R, hidden] float NDArray into a flat buffer
    /// (runtime outputs can come back with a padded row pitch).
    private static func copyRows(_ nd: NDArray, rows: Int, hidden: Int,
                                 into dst: inout [Float], at base: Int) {
        nd.view(as: Float.self).withUnsafePointer { src, _, strides in
            let rowStride = strides[1], elemStride = strides[2]
            dst.withUnsafeMutableBufferPointer { d in
                for r in 0..<rows {
                    if elemStride == 1 {
                        d.baseAddress!.advanced(by: base + r * hidden)
                            .update(from: src.advanced(by: r * rowStride), count: hidden)
                    } else {
                        for c in 0..<hidden { d[base + r * hidden + c] = src[r * rowStride + c * elemStride] }
                    }
                }
            }
        }
    }

    /// Assemble the prompt embeds, prefill, and greedily step until EOS.
    private func decode(
        prefillName: String, bucket: Int, segments: [Segment], maxNew: Int
    ) async throws -> [Int32] {
        let hidden = self.hidden
        var flat = [Float](repeating: 0, count: bucket * hidden)
        var promptLen = 0
        for seg in segments {
            switch seg {
            case .host(let e):
                let n = e.count / hidden
                flat.withUnsafeMutableBufferPointer { d in
                    e.withUnsafeBufferPointer { s in
                        d.baseAddress!.advanced(by: promptLen * hidden)
                            .update(from: s.baseAddress!, count: n * hidden)
                    }
                }
                promptLen += n
            case .device(let nd, let rows):
                Self.copyRows(nd, rows: rows, hidden: hidden, into: &flat, at: promptLen * hidden)
                promptLen += rows
            }
        }
        precondition(promptLen <= bucket, "prompt \(promptLen) > bucket \(bucket)")
        var embedsND = NDArray(shape: [1, bucket, hidden], scalarType: .float32)
        var mv = embedsND.mutableView(as: Float.self)
        mv.withUnsafeMutablePointer { ptr, _, _ in
            flat.withUnsafeBufferPointer { s in ptr.update(from: s.baseAddress!, count: bucket * hidden) }
        }

        var lastIdx = NDArray(shape: [1], scalarType: .int32)
        lastIdx.setInt32(at: 0, to: Int32(promptLen - 1))

        let prefill = try await fn(prefillName)
        let tPre = CFAbsoluteTimeGetCurrent()
        var out = try await prefill.run(
            inputs: ["embeds": embedsND, "last_idx": lastIdx],
            states: InferenceFunction.MutableViews())
        guard let tok0 = out.remove("token")?.ndArray,
              let kOut = out.remove("k_out")?.ndArray,
              let vOut = out.remove("v_out")?.ndArray else {
            throw ASRError.missingOutput("prefill outputs")
        }
        var tok = tok0.view(as: Int32.self).withUnsafePointer { p, _, _ in p[0] }
        loadPrefillCaches(kOut: kOut, vOut: vOut, rows: bucket)
        lastPrefillMs = (CFAbsoluteTimeGetCurrent() - tPre) * 1000

        let step = try await fn(Self.stepName)
        var ids: [Int32] = []
        var tokND = NDArray(shape: [1], scalarType: .int32)
        var posND = NDArray(shape: [1], scalarType: .int32)
        var pos = promptLen
        while ids.count < maxNew, tok != eosId, pos < maxSeq {
            try Task.checkCancellation()   // a cancelled live refresh stops here
            // Repetition guard (same as Qwen3-ASR): stop on a long sustained
            // short-period cycle — a greedy decoder loop on non-speech input.
            let repeatWindow = 32
            if ids.count >= repeatWindow {
                let tail = Array(ids.suffix(repeatWindow))
                for period in 1...3
                where (period..<repeatWindow).allSatisfy({ tail[$0] == tail[$0 - period] }) {
                    // Keep one copy of the cycle; drop the looping repeats.
                    return Array(ids.dropLast(repeatWindow - period))
                }
            }
            ids.append(tok)
            // Cap reached: this token is the last one kept, so don't run a step
            // whose output would be discarded.
            if ids.count == maxNew { break }
            tokND.setInt32(at: 0, to: tok)
            posND.setInt32(at: 0, to: Int32(pos))
            var st = InferenceFunction.MutableViews()
            st.insert(&kCache, for: "k_cache")
            st.insert(&vCache, for: "v_cache")
            var sOut = try await step.run(inputs: ["tok": tokND, "pos": posND], states: st)
            guard let nxt = sOut.remove("token")?.ndArray else {
                throw ASRError.missingOutput("token")
            }
            tok = nxt.view(as: Int32.self).withUnsafePointer { p, _, _ in p[0] }
            pos += 1
        }
        return ids
    }

    /// v2: one dispatch runs the prompt splice, the prefill and the greedy decode
    /// (`decode_g5_<F>`); seq[:n] are the tokens in order. The host replays the 0.x
    /// loop's stop rules (EOS, cap, repetition guard) over them — the graph stops at
    /// the same points, so the replay never runs past the tokens it was given.
    private func decodeLoop(window: Window, audioEmbeds: NDArray, rows: Int) async throws -> [Int32] {
        var rowsND = NDArray(shape: [1], scalarType: .int32)
        rowsND.setInt32(at: 0, to: Int32(rows))
        // Assets built with one decode loop (the load-safety rule: one while loop per asset)
        // carry only the largest window's `decode_g5_<F>`: a smaller window's audio rows are
        // zero-padded to its row count (rows past `rows` are never attended).
        let target = decodeWindow(for: window)
        var embeds = audioEmbeds
        if target.audioRows != window.audioRows {
            embeds = Self.padRows(audioEmbeds, to: target.audioRows)
        }
        let f = try await fn(target.decodeLoopName)
        let tPre = CFAbsoluteTimeGetCurrent()
        var out = try await f.run(inputs: ["audio_embeds": embeds, "rows": rowsND],
                                  states: InferenceFunction.MutableViews())
        let seq = try LoopDecode.tokens(&out)
        lastPrefillMs = (CFAbsoluteTimeGetCurrent() - tPre) * 1000
        return LoopDecode.replayGreedy(seq, eos: [eosId], maxNew: maxDecodeTokens)
    }

    /// [1, R, d] f16 -> [1, rows, d] f16 (zero rows appended).
    static func padRows(_ src: NDArray, to rows: Int) -> NDArray {
        let shape = src.shape
        var dst = NDArray(shape: [1, rows, shape[2]], scalarType: .float16)
        let n = shape[1] * shape[2]
        src.view(as: Float16.self).withUnsafePointer { s, _, strides in
            var mv = dst.mutableView(as: Float16.self)
            mv.withUnsafeMutablePointer { d, _, _ in
                d.update(repeating: 0, count: rows * shape[2])
                if strides[2] == 1 && strides[1] == shape[2] {
                    d.update(from: s, count: n)
                } else {
                    for r in 0..<shape[1] { for c in 0..<shape[2] { d[r * shape[2] + c] = s[r * strides[1] + c * strides[2]] } }
                }
            }
        }
        return dst
    }

    /// Copy the functional prefill's caches [L, KV, rows, D] into the persistent
    /// state buffers [L, 1, KV, maxSeq, D] at rows [0, rows).
    private func loadPrefillCaches(kOut: NDArray, vOut: NDArray, rows: Int) {
        if kvScalarType == .float16 {
            copyPrefillCache(Float16.self, kOut, into: &kCache, rows: rows)
            copyPrefillCache(Float16.self, vOut, into: &vCache, rows: rows)
        } else {
            copyPrefillCache(Float.self, kOut, into: &kCache, rows: rows)
            copyPrefillCache(Float.self, vOut, into: &vCache, rows: rows)
        }
    }

    private func copyPrefillCache<Element: BitwiseCopyable>(
        _: Element.Type, _ src: NDArray, into dst: inout NDArray, rows: Int
    ) {
        let d = headDim, kv = kvHeads, layers = numLayers
        let maxSeq = self.maxSeq
        src.view(as: Element.self).withUnsafePointer { s, _, strides in
            let sl = strides[0], sh = strides[1], sr = strides[2], sd = strides[3]
            var mv = dst.mutableView(as: Element.self)
            mv.withUnsafeMutablePointer { p, _, _ in
                for l in 0..<layers {
                    for h in 0..<kv {
                        let dstBase = ((l * kv + h) * maxSeq) * d
                        if sd == 1, sr == d {
                            p.advanced(by: dstBase)
                                .update(from: s.advanced(by: l * sl + h * sh), count: rows * d)
                        } else if sd == 1 {
                            for r in 0..<rows {
                                p.advanced(by: dstBase + r * d)
                                    .update(from: s.advanced(by: l * sl + h * sh + r * sr), count: d)
                            }
                        } else {
                            for r in 0..<rows {
                                let srcBase = l * sl + h * sh + r * sr
                                for e in 0..<d { p[dstBase + r * d + e] = s[srcBase + e * sd] }
                            }
                        }
                    }
                }
            }
        }
    }
}
