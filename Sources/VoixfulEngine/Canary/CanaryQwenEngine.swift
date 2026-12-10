// Canary-Qwen 2.5B engine — SALM: Conformer encoder + Qwen3-1.7B decoder.
//
// Two modes sharing one asset:
//   ASR pass  (LoRA-merged Qwen3):  mel -> encode_<T> -> [pre ; audio ; post]
//             prompt embeds -> prefill_asr_<L> -> step_asr loop -> transcript.
//   Format pass (pristine Qwen3-1.7B-instruct): the transcript's TOKEN IDS —
//             no host BPE encoder needed — spliced into a formatting prompt
//             -> prefill_llm_<L> -> step_llm loop -> markdown bullets.
//
// The format pass runs when VOIXFUL_CANARY_FORMAT is set (e.g. "bullets" —
// any value enables the convert-time prompt; the CLI's --bullets flag sets
// it). transcribe() then returns the formatted text, so every existing
// surface (file CLI, live mic) gets formatting without protocol changes.
//
// KV caches are engine-owned NDArrays passed as function states to prefill +
// every step (Cohere decode pattern). Generated tokens write their cache rows
// at TRUE positions, progressively overwriting the prefill bucket's padded
// rows; the step graph masks keys > pos, so bucket padding is invisible.
//
// AR decode pays the ~4.5 ms/dispatch floor; transcription is short
// (~1 token/word) and the format pass is bounded by the bullet list length.
//
// v2 assets (`"graph": "v2"` in canary.json; convert/canary-qwen convert_v2):
// `encode_<W>` + `prefill_cq_<W>` per window, `prefill_cqfmt_<B>` per
// formatting bucket and ONE loop function `decode_cq` (the MPSGraph
// WhileOpHandler load-crash rule) that runs the whole greedy decode for both
// passes: `mode` 1 = ASR (LoRA-merged q/v), 0 = formatting (pristine q/v).
// The engine only splices nothing: prompts are assembled in-graph.

import CoreAI
import Foundation

public actor CanaryQwenEngine {
    private let model: AIModel
    private let detokenizer: GraniteBPEDetokenizer   // same tokens.json format
    private let melExtractor: MelExtractor
    private var loaded: [String: InferenceFunction] = [:]
    private var pending: [String: Task<InferenceFunction?, Never>] = [:]

    struct Window {
        let melFrames: Int
        let audioLen: Int      // melFrames / 8
        let asrBucket: Int
        var encodeName: String { "encode_\(melFrames)" }
        var prefillName: String { "prefill_asr_\(asrBucket)" }
        /// v2 assets: the right-sized ASR prompt prefill for this window.
        var v2PrefillName: String { "prefill_cq_\(melFrames)" }
    }

    private let windows: [Window]
    private let eosId: Int32
    private let maxSeq: Int

    /// ASR decode cap (`generate(maxNew:)` below) — the loop stops here whether
    /// or not EOS was reached, so a chunk transcribing to more tokens loses its
    /// tail at the decoder. Bounds `maxAudioSamples` alongside the encoder window.
    private static let maxDecodeTokens = 256

    /// Largest single-pass audio — the SMALLER of the encoder window (max mel
    /// frames × 160) and the decoder token budget (`maxDecodeTokens` at a fast
    /// ~7 tokens/s ≈ 36 s). Long-form callers segment below this.
    public nonisolated var maxAudioSamples: Int {
        let encoderWindow = (windows.map(\.melFrames).max() ?? 1500) * 160
        let decoderBudget = (Self.maxDecodeTokens / 7) * 16_000
        return min(encoderWindow, decoderBudget)
    }
    private let embedN: Int
    private let asrPre: [Int32], asrPost: [Int32]
    private let fmtPre: [Int32], fmtPost: [Int32]
    private let fmtBuckets: [Int]

    // KV caches, shared by prefill + step within a pass (state tensors).
    private var kCache: NDArray
    private var vCache: NDArray
    /// Element type of the KV state I/O the loaded decode graph expects —
    /// `.float16` (fast path, decoder can land on the ANE) or `.float32`
    /// (legacy assets). Detected once at load; drives cache allocation and the
    /// prefill-cache copy so old fp32 assets keep working unchanged.
    private let kvScalarType: NDArray.ScalarType
    /// v2 asset: in-graph prompt splice + one decode loop (see the header).
    private let isV2: Bool
    private static let v2LoopName = "decode_cq"

    private static let nMels = 128
    private static let hidden = 2048
    private static let trace = ProcessInfo.processInfo.environment["CANARY_TRACE"] != nil
    private static var formatMode: Bool {
        ProcessInfo.processInfo.environment["VOIXFUL_CANARY_FORMAT"] != nil
    }

    public init(modelURL: URL, piecesURL: URL) async throws {
        _ = piecesURL  // self-contained: canary.json + tokens.json in the asset
        let manifestURL = modelURL.appendingPathComponent("canary.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (m["format"] as? Int) == 1,
              let eos = m["eos_id"] as? Int,
              let maxSeq = m["max_seq"] as? Int,
              let embedN = m["embed_n"] as? Int,
              let asrPre = m["asr_pre_ids"] as? [Int],
              let asrPost = m["asr_post_ids"] as? [Int],
              let fmtPre = m["fmt_pre_ids"] as? [Int],
              let fmtPost = m["fmt_post_ids"] as? [Int],
              let fmtBuckets = m["fmt_buckets"] as? [Int],
              let windowList = m["windows"] as? [[String: Any]]
        else {
            throw ASRError.modelLoadFailed("missing/malformed canary.json in \(modelURL.path)")
        }
        self.eosId = Int32(eos)
        let isV2 = (m["graph"] as? String) == "v2"
        self.isV2 = isV2
        self.maxSeq = maxSeq
        self.embedN = embedN
        self.asrPre = asrPre.map(Int32.init)
        self.asrPost = asrPost.map(Int32.init)
        self.fmtPre = fmtPre.map(Int32.init)
        self.fmtPost = fmtPost.map(Int32.init)
        self.fmtBuckets = fmtBuckets.sorted()
        self.windows = windowList.compactMap { w in
            guard let f = w["mel_frames"] as? Int, let a = w["audio_len"] as? Int,
                  let b = w["asr_bucket"] as? Int else { return nil }
            return Window(melFrames: f, audioLen: a, asrBucket: b)
        }.sorted { $0.melFrames < $1.melFrames }
        guard !windows.isEmpty else { throw ASRError.modelLoadFailed("canary.json has no windows") }
        self.detokenizer = try GraniteBPEDetokenizer(
            tokensURL: modelURL.appendingPathComponent("tokens.json"))
        self.melExtractor = MelExtractor(frameStartOffset: (512 - 400) / 2)

        // v2 assets default to the GPU (the loop graph is built for it);
        // VOIXFUL_COMPUTE still overrides.
        let opts = isV2 && ProcessInfo.processInfo.environment["VOIXFUL_COMPUTE"] == nil
            ? SpecializationOptions(preferredComputeUnitKind: .gpu) : specializationOptions()
        do {
            if let cached = try AIModelCache.default.model(for: modelURL, options: opts) {
                self.model = cached
            } else {
                self.model = try await AIModel.specialize(
                    contentsOf: modelURL, options: opts,
                    cache: AIModelCache.default, cachePolicy: .persistent
                )
            }
        } catch {
            throw ASRError.modelLoadFailed("specialize(\(modelURL.path)): \(error)")
        }
        // 28 layers, 8 KV heads, head_dim 128 — [L,1,KV,maxSeq,D]. The element
        // type is whatever the decode graph's KV state actually declares: fp16
        // for new assets (fp16 state I/O lets the AR decoder land on the ANE —
        // the runtime rejects fp32 MemRef states), fp32 for legacy assets. Both
        // keep working; only the allocation dtype and the prefill-cache copy
        // (loadPrefillCaches) differ. See CanaryQwenEngine header + models.py.
        //
        // Preferred detection is the graph's own state descriptor (authoritative,
        // works on assets that predate the manifest flag); the canary.json
        // "kv_dtype" field is a fallback, defaulting to fp32 for old assets.
        let loadedModel = self.model
        var graphKV: NDArray.ScalarType? = nil
        if let desc = loadedModel.functionDescriptor(for: "step_asr"),
           case .ndArray(let nd)? = desc.stateDescriptor(of: "k_cache") {
            graphKV = nd.scalarType
        }
        self.kvScalarType = Self.kvScalarType(
            graphDtype: graphKV, manifestKVDtype: m["kv_dtype"] as? String)
        let cacheRows = isV2 ? 1 : maxSeq   // v2: the K/V never leave the device graphs
        self.kCache = NDArray(shape: [28, 1, 8, cacheRows, 128], scalarType: self.kvScalarType)
        self.vCache = NDArray(shape: [28, 1, 8, cacheRows, 128], scalarType: self.kvScalarType)
        if self.kvScalarType == .float16 {
            self.kCache.zeroFloat16()
            self.vCache.zeroFloat16()
        } else {
            self.kCache.zeroFloat32()
            self.vCache.zeroFloat32()
        }
    }

    /// Resolve the KV cache element type. Preferred source is the loaded decode
    /// graph's own state descriptor (`graphDtype`) — authoritative and present
    /// even on assets converted before any manifest flag. Falls back to the
    /// `canary.json` "kv_dtype" field, and finally to fp32 (legacy assets that
    /// declare neither). Anything other than fp16 maps to the fp32 legacy path.
    /// Pure and deterministic so it can be unit-tested without an asset.
    static func kvScalarType(
        graphDtype: NDArray.ScalarType?, manifestKVDtype: String?
    ) -> NDArray.ScalarType {
        if let g = graphDtype { return g == .float16 ? .float16 : .float32 }
        if manifestKVDtype == "float16" { return .float16 }
        return .float32
    }

    private func fn(_ name: String) async throws -> InferenceFunction {
        if let f = loaded[name] { return f }
        if let t = pending.removeValue(forKey: name) {
            if let f = await t.value {
                loaded[name] = f
                return f
            }
        }
        guard let f = try model.loadFunction(named: name) else {
            throw ASRError.missingFunction(name)
        }
        loaded[name] = f
        return f
    }

    public func prewarm() {
        guard ProcessInfo.processInfo.environment["VOIXFUL_PREWARM"] != "0" else { return }
        guard let smallest = windows.first else { return }
        var names = isV2 ? [smallest.encodeName, smallest.v2PrefillName, Self.v2LoopName]
            : [smallest.encodeName, smallest.prefillName, "step_asr", "embed_\(embedN)"]
        if Self.formatMode, let fb = fmtBuckets.first {
            names += isV2 ? ["prefill_cqfmt_\(fb)"] : ["prefill_llm_\(fb)", "step_llm"]
        }
        let model = self.model
        for name in names where loaded[name] == nil && pending[name] == nil {
            pending[name] = Task.detached(priority: .userInitiated) {  // on the path to the next pass (utility is I/O-throttled in a background host)
                (try? model.loadFunction(named: name)) ?? nil
            }
        }
    }

    /// One transcription at a time: the K/V caches live on the actor, and actor
    /// reentrancy would otherwise let an overlapping call (e.g. a live-mic
    /// refresh still draining when finalize starts) overwrite them mid-decode.
    private let transcribeGate = SerialGate()

    public func transcribe(audio: [Float]) async throws -> Transcript {
        try await transcribeGate.withLock { try await transcribeLocked(audio: audio) }
    }

    private func transcribeLocked(audio: [Float]) async throws -> Transcript {
        let t0 = CFAbsoluteTimeGetCurrent()
        let melFlat = await melExtractor.extract(samples: audio)
        let realT = melFlat.count / Self.nMels
        let window = windows.first(where: { $0.melFrames >= realT }) ?? windows[windows.count - 1]
        let useT = min(realT, window.melFrames)
        // Canary's NeMo preprocessor has `normalize: per_feature` — same as
        // Parakeet's. Skipping this leaves the encoder embeds near-orthogonal
        // to reference (measured cos 0.08).
        let normFlat = perFeatureNormalize(melFlat, nMels: Self.nMels, frames: realT)

        var melND = NDArray(shape: [1, Self.nMels, window.melFrames], scalarType: .float32)
        var melMV = melND.mutableView(as: Float.self)
        melMV.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: Self.nMels * window.melFrames)
            for m in 0..<Self.nMels {
                let src = m * realT, dst = m * window.melFrames
                for t in 0..<useT { ptr[dst + t] = normFlat[src + t] }
            }
        }
        var lenND = NDArray(shape: [1], scalarType: .int32)
        lenND.setInt32(at: 0, to: Int32(useT))
        let tMel = CFAbsoluteTimeGetCurrent()

        let encode = try await fn(window.encodeName)
        try Task.checkCancellation()   // superseded during mel: skip the (uninterruptible) encode
        var encOut = try await encode.run(
            inputs: ["mel": melND, "mel_length": lenND],
            states: InferenceFunction.MutableViews())
        guard let audioEmbeds = encOut.remove("audio_embeds")?.ndArray else {
            throw ASRError.missingOutput("audio_embeds")
        }
        let aReal = (useT + 7) / 8
        let tEnc = CFAbsoluteTimeGetCurrent()
        // A superseded pass (cancelled while encoding) stops here instead of
        // decoding and holding the gate in front of the pass that replaced it.
        try Task.checkCancellation()
        if isV2 {
            return try await finishV2(window: window, audioEmbeds: audioEmbeds, rows: aReal,
                                      audioSeconds: Double(audio.count) / 16_000, realT: realT,
                                      t0: t0, tMel: tMel, tEnc: tEnc)
        }

        // ASR pass.
        let preE = try await embedIDs(asrPre)
        let postE = try await embedIDs(asrPost)
        let transcriptIds = try await decode(
            prefillName: window.prefillName, stepName: "step_asr",
            bucket: window.asrBucket,
            segments: [.host(preE), .device(audioEmbeds, rows: aReal), .host(postE)],
            maxNew: Self.maxDecodeTokens)
        let tASR = CFAbsoluteTimeGetCurrent()

        var text = detokenizer.decode(transcriptIds)
        var tFmt = tASR
        if Self.formatMode, !transcriptIds.isEmpty {
            // Append a pre-closed empty think block ("<think>\n\n</think>\n\n",
            // Qwen3's canonical no-think assistant prefix) so generation starts
            // at the answer. The /no_think soft switch alone is a sampled
            // behavior and flips under palette4/fp16 noise (measured: 384
            // tokens of reasoning instead of bullets).
            let noThink: [Int32] = [151667, 271, 151668, 271]
            let fpreE = try await embedIDs(fmtPre)
            let trE = try await embedIDs(transcriptIds)
            let fpostE = try await embedIDs(fmtPost + noThink)
            let need = fmtPre.count + transcriptIds.count + fmtPost.count + noThink.count
            if let bucket = fmtBuckets.first(where: { $0 >= need }) {
                let fmtIds = try await decode(
                    prefillName: "prefill_llm_\(bucket)", stepName: "step_llm",
                    bucket: bucket,
                    segments: [.host(fpreE), .host(trE), .host(fpostE)],
                    maxNew: 384)
                let formatted = Self.stripThink(detokenizer.decode(fmtIds))
                if !formatted.isEmpty { text = formatted }
            }
            tFmt = CFAbsoluteTimeGetCurrent()
        }

        if Self.trace {
            let line = String(
                format: "[canary/timing] audio=%.1fs melT=%d (window=%d) | mel=%.0fms "
                    + "encode=%.0fms asr=%.0fms (%d tok) fmt=%.0fms\n",
                Double(audio.count) / 16_000, realT, window.melFrames,
                (tMel - t0) * 1000, (tEnc - tMel) * 1000, (tASR - tEnc) * 1000,
                transcriptIds.count, (tFmt - tASR) * 1000)
            FileHandle.standardError.write(Data(line.utf8))
        }
        return Transcript(text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                          segments: [], language: nil)
    }

    // MARK: - v2 (in-graph prompt splice, one decode loop)

    private static func scalar(_ v: Int32) -> NDArray {
        var a = NDArray(shape: [1], scalarType: .int32)
        a.setInt32(at: 0, to: v)
        return a
    }

    /// Run the one loop function from a prefill's (first, plen, kv).
    private func runLoop(_ p: inout InferenceFunction.Outputs, mode: Int32, maxNew: Int) async throws -> [Int32] {
        guard let first = p.remove("first")?.ndArray, let plen = p.remove("plen")?.ndArray,
              let kv = p.remove("kv")?.ndArray else { throw ASRError.missingOutput("first/plen/kv") }
        try Task.checkCancellation()
        let loop = try await fn(Self.v2LoopName)
        var out = try await loop.run(
            inputs: ["first": first, "plen": plen, "kv": kv, "mode": Self.scalar(mode),
                     "maxn": Self.scalar(Int32(maxNew))],
            states: InferenceFunction.MutableViews())
        return LoopDecode.replayGreedy(try LoopDecode.tokens(&out), eos: [eosId], maxNew: maxNew)
    }

    private func finishV2(window: Window, audioEmbeds: NDArray, rows: Int, audioSeconds: Double, realT: Int,
                          t0: Double, tMel: Double, tEnc: Double) async throws -> Transcript {
        let prefill = try await fn(window.v2PrefillName)
        var p = try await prefill.run(inputs: ["audio_embeds": audioEmbeds, "rows": Self.scalar(Int32(rows))],
                                      states: InferenceFunction.MutableViews())
        let tPre = CFAbsoluteTimeGetCurrent()
        let transcriptIds = try await runLoop(&p, mode: 1, maxNew: Self.maxDecodeTokens)
        let tASR = CFAbsoluteTimeGetCurrent()
        var text = detokenizer.decode(transcriptIds)
        var tFmt = tASR
        if Self.formatMode, !transcriptIds.isEmpty {
            // Same prompt as the v1 path: the transcript ids spliced into the
            // formatting prompt, then a pre-closed empty think block.
            let noThink: [Int32] = [151667, 271, 151668, 271]
            let ids = fmtPre + transcriptIds + fmtPost + noThink
            if let bucket = fmtBuckets.first(where: { $0 >= ids.count }) {
                var idsND = NDArray(shape: [bucket], scalarType: .int32)
                var mv = idsND.mutableView(as: Int32.self)
                mv.withUnsafeMutablePointer { ptr, _, _ in
                    ptr.update(repeating: 0, count: bucket)
                    for (i, t) in ids.enumerated() { ptr[i] = t }
                }
                let fp = try await fn("prefill_cqfmt_\(bucket)")
                var po = try await fp.run(inputs: ["ids": idsND, "n": Self.scalar(Int32(ids.count))],
                                          states: InferenceFunction.MutableViews())
                let fmtIds = try await runLoop(&po, mode: 0, maxNew: 384)
                let formatted = Self.stripThink(detokenizer.decode(fmtIds))
                if !formatted.isEmpty { text = formatted }
            }
            tFmt = CFAbsoluteTimeGetCurrent()
        }
        if Self.trace {
            let line = String(
                format: "[canary/timing] v2 audio=%.1fs melT=%d (window=%d) rows=%d | mel=%.0fms "
                    + "encode=%.1fms prefill=%.1fms loop=%.1fms (%d tok) fmt=%.0fms\n",
                audioSeconds, realT, window.melFrames, rows, (tMel - t0) * 1000, (tEnc - tMel) * 1000,
                (tPre - tEnc) * 1000, (tASR - tPre) * 1000, transcriptIds.count, (tFmt - tASR) * 1000)
            FileHandle.standardError.write(Data(line.utf8))
        }
        return Transcript(text: text.trimmingCharacters(in: .whitespacesAndNewlines), segments: [], language: nil)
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
        var idsND = NDArray(shape: [1, embedN], scalarType: .int32)
        var mv = idsND.mutableView(as: Int32.self)
        mv.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: embedN)
            for (i, t) in ids.enumerated() { ptr[i] = t }
        }
        let embed = try await fn("embed_\(embedN)")
        var out = try await embed.run(inputs: ["ids": idsND], states: InferenceFunction.MutableViews())
        guard let e = out.remove("embeds")?.ndArray else { throw ASRError.missingOutput("embeds") }
        var flat = [Float](repeating: 0, count: ids.count * Self.hidden)
        e.view(as: Float.self).withUnsafePointer { src, _, _ in
            flat.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress!.update(from: src, count: ids.count * Self.hidden)
            }
        }
        return flat
    }

    /// Assemble the prompt embeds, prefill, and greedily step until EOS.
    private func decode(
        prefillName: String, stepName: String, bucket: Int,
        segments: [Segment], maxNew: Int
    ) async throws -> [Int32] {
        var embedsND = NDArray(shape: [1, bucket, Self.hidden], scalarType: .float32)
        var promptLen = 0
        var mv = embedsND.mutableView(as: Float.self)
        mv.withUnsafeMutablePointer { ptr, _, _ in
            ptr.update(repeating: 0, count: bucket * Self.hidden)
            for seg in segments {
                switch seg {
                case .host(let flat):
                    let n = flat.count / Self.hidden
                    flat.withUnsafeBufferPointer { src in
                        ptr.advanced(by: promptLen * Self.hidden)
                            .update(from: src.baseAddress!, count: n * Self.hidden)
                    }
                    promptLen += n
                case .device(let nd, let rows):
                    nd.view(as: Float.self).withUnsafePointer { src, _, _ in
                        ptr.advanced(by: promptLen * Self.hidden)
                            .update(from: src, count: rows * Self.hidden)
                    }
                    promptLen += rows
                }
            }
        }
        precondition(promptLen <= bucket, "prompt \(promptLen) > bucket \(bucket)")

        // CANARY_DUMP=<dir>: write the assembled prompt embeds + prompt len
        // for offline python-runtime replay (debugging aid).
        if let dir = ProcessInfo.processInfo.environment["CANARY_DUMP"] {
            embedsND.view(as: Float.self).withUnsafePointer { p, _, _ in
                let data = Data(bytes: p, count: bucket * Self.hidden * 4)
                try? data.write(to: URL(fileURLWithPath: "\(dir)/swift_embeds_\(prefillName).bin"))
            }
            try? "\(promptLen)".write(
                toFile: "\(dir)/swift_promptlen_\(prefillName).txt", atomically: true, encoding: .utf8)
        }

        var lastIdx = NDArray(shape: [1], scalarType: .int32)
        lastIdx.setInt32(at: 0, to: Int32(promptLen - 1))

        // Prefill is FUNCTIONAL (caches as plain outputs): in-graph state
        // writes corrupt concurrent compute in deep graphs (measured — see
        // convert/canary-qwen bisect). The host loads the returned caches
        // into the persistent state buffers once per pass; the step function
        // then updates them statefully (one-hot write, Cohere-proven).
        let prefill = try await fn(prefillName)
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

        let step = try await fn(stepName)
        var ids: [Int32] = []
        var tokND = NDArray(shape: [1], scalarType: .int32)
        var posND = NDArray(shape: [1], scalarType: .int32)
        var pos = promptLen
        while ids.count < maxNew, tok != eosId, pos < maxSeq {
            try Task.checkCancellation()   // a cancelled live refresh stops here
            // Repetition guard: greedy AR decode loops on non-speech input
            // ("the rest the rest ..."); at ~150 ms/step a runaway pass costs
            // ~40 s. Cut when the tail is a short repeating cycle.
            if ids.count >= 12 {
                let tail = Array(ids.suffix(12))
                for period in 1...3 {
                    if (period..<12).allSatisfy({ tail[$0] == tail[$0 - period] }) {
                        return ids
                    }
                }
            }
            ids.append(tok)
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

    /// Copy the functional prefill's caches [28, 8, rows, 128] into the
    /// persistent state buffers [28, 1, 8, maxSeq, 128] at rows [0, rows).
    /// The prefill's k_out/v_out come back in the same element type as the KV
    /// state (`kvScalarType`) — fp16 for new assets, fp32 for legacy — so the
    /// element copy is done through the matching pointer type.
    private func loadPrefillCaches(kOut: NDArray, vOut: NDArray, rows: Int) {
        if kvScalarType == .float16 {
            copyPrefillCache(Float16.self, kOut, into: &kCache, rows: rows)
            copyPrefillCache(Float16.self, vOut, into: &vCache, rows: rows)
        } else {
            copyPrefillCache(Float.self, kOut, into: &kCache, rows: rows)
            copyPrefillCache(Float.self, vOut, into: &vCache, rows: rows)
        }
    }

    /// Strided element copy of one prefill cache into its persistent buffer,
    /// generic over the element type so the same logic serves both the fp16 and
    /// the legacy fp32 KV layouts (`Element` == `Float16` or `Float`).
    private func copyPrefillCache<Element: BitwiseCopyable>(
        _: Element.Type, _ src: NDArray, into dst: inout NDArray, rows: Int
    ) {
        let d = 128, kv = 8, layers = 28
        let maxSeq = self.maxSeq
        // Honor the source view's STRIDES — runtime outputs of this size come
        // back with padded row pitches, so a dense flat copy scrambles rows
        // (measured: step 1 fine, step 2+ garbage). Strides are in ELEMENTS,
        // so the arithmetic is identical for fp16 and fp32.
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
                                for e in 0..<d {
                                    p[dstBase + r * d + e] = s[srcBase + e * sd]
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Drop a leading Qwen3 `<think>...</think>` block (empty under /no_think).
    static func stripThink(_ s: String) -> String {
        guard let open = s.range(of: "<think>"),
              let close = s.range(of: "</think>") else {
            return s.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var t = s
        t.removeSubrange(open.lowerBound..<close.upperBound)
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
