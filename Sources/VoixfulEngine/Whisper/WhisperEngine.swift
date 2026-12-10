// Whisper — attention encoder-decoder (AED) engine. Same shape as Cohere
// Transcribe (full-context Conformer/Transformer encoder feeding an
// autoregressive cross-attention decoder), so the runtime structure mirrors
// `CohereTranscribeEngine`. The Whisper-specific differences:
//
//   - FIXED 30 s input: Whisper always pads/truncates audio to 30 s -> 3000
//     log-mel frames -> the encoder downsamples 2x to 1500 frames. So the
//     single-pass window is inherently 30 s; `maxAudioSamples` = 30·16000.
//     (Long-form is handled by the shared LongForm segmenter.)
//   - Whisper's own log-mel front-end (see `WhisperMel`): 80 mel channels for
//     tiny/base/small/medium/large-v1/v2, 128 for large-v3; log10 + global
//     (x+4)/4 normalization, no pre-emphasis.
//   - Byte-level BPE tokenizer (see `WhisperTokenizer`), NOT SentencePiece.
//   - Decoder priming: the decode loop starts from the checkpoint's forced
//     prefix — multilingual: <|startoftranscript|> <|lang|> <|transcribe|>
//     <|notimestamps|>; English-only (`.en`): <|startoftranscript|>
//     <|notimestamps|> (no language, no task token) — then text tokens until
//     <|endoftext|> (EOT). See `buildPrefix`.
//
// The asset is self-contained: `whisper.json` (architecture constants + special
// token ids) and `tokens.txt` (byte-level BPE vocab) are bundled inside the
// .aimodel at convert time, so the specialize cache keys on the final contents.
//
//   whisper_encode(input_features[1,nMels,3000]) -> encoder_hidden_states[1,1500,d]
//   whisper_decode(input_id, position_id, encoder_hidden_states,
//                  self_attention_mask[1,1,1,M], k_cache[L,1,H,M,D], v_cache[…])
//       -> logits[1,1,vocab], k_cache_out, v_cache_out
//
// Both functions are stateless — the host owns the self-attention KV cache and
// builds the causal mask (mirroring Cohere's legacy `decode_step`).
//
// v2 assets (convert/whisper `--graph v2`, see whisper_convert/fast.py) replace
// the pair with
//   whisper_encode_kv(input_features) -> cross_k, cross_v [L,H,1500,D] f16
//       (the encoder AND every decoder layer's cross-attention K/V, once)
//   whisper_decode_k<K>(toks[K], nforced, pos, cross_k, cross_v,
//                       k_cache, v_cache [L,H,M,D] f16) -> tokens[K], new_k, new_v
//       (K greedy steps per dispatch, the greedy rule in-graph; the forced
//       prompt shares the first dispatch). See `decodeUnrolled`.
// The engine picks the v2 path when both functions exist; 0.x assets keep the
// one-step path. Whisper
// cross-attention needs no mask: the encoder always sees the full 30 s window,
// so every one of the 1500 encoder frames is valid.

import Accelerate
import CoreAI
import Foundation

public actor WhisperEngine {
    private let model: AIModel
    private let available: Set<String>
    private var loaded: [String: InferenceFunction] = [:]
    private var pending: [String: Task<InferenceFunction?, Never>] = [:]
    private let tokenizer: WhisperTokenizer
    private let mel: WhisperMel
    private let cfg: Config
    /// v2 assets: steps per `whisper_decode_k<K>` dispatch (nil = 0.x one-step path).
    private let unroll: Int?
    static let encodeKVName = "whisper_encode_kv"
    static let decodeUnrolledPrefix = "whisper_decode_k"
    /// v3 assets: the whole greedy decode as one in-graph while loop.
    static let decodeLoopName = "whisper_decode_loop"
    /// The asset has `whisper_encode_kv` + `whisper_decode_loop` (one decode dispatch per pass).
    private let hasLoop: Bool
    /// Right-sized loop (v4 assets): `whisper_decode_loop_m<M>` decodes with an M-row cache;
    /// a pass that reaches position M - 1 without <|endoftext|> is continued by
    /// `whisper_decode_loop_c<M-1>` (the full-size loop that prefills the first M - 1
    /// positions in one parallel pass). nil = the full-size loop only.
    private let shortLoop: (cap: Int, name: String, cont: String)?
    static let shortLoopPrefix = "whisper_decode_loop_m"
    static let contLoopPrefix = "whisper_decode_loop_c"
    /// v2 prompt prefill `whisper_prefill_p<P>k<K>` (P = prompt length), when present.
    private let prefillName: String?

    /// Architecture constants + special token ids, read from the asset's
    /// `whisper.json` so a model-size swap (base/small/large-v3) needs no code
    /// change. All shapes the graphs were traced against live here.
    struct Config {
        let nMels: Int
        let melFrames: Int      // 3000 (30 s)
        let chunkSamples: Int   // 480000 (30 s @ 16 kHz)
        let sampleRate: Int
        let nFFT: Int
        let hop: Int
        let tEnc: Int           // encoder output frames (1500)
        let dModel: Int
        let nLayers: Int
        let nHeads: Int
        let headDim: Int
        let vocab: Int
        let maxCacheLen: Int    // decoder token cap (self-attention cache slots)
        let sot: Int32          // <|startoftranscript|>
        let eot: Int32          // <|endoftext|>
        let transcribe: Int32   // <|transcribe|>
        let noTimestamps: Int32 // <|notimestamps|>
        let langToken: Int32    // <|en|> (or the requested locale's language)
        let specialStart: Int   // first special-token id (tokenizer skips >= this)
        let isMultilingual: Bool // false for English-only (`.en`) checkpoints
        let languages: [String: Int]
        let englishDefault: Int
    }

    private static let maskNeg: Float = -1e9
    private static let traceDecode = ProcessInfo.processInfo.environment["WHISPER_TRACE"] != nil

    /// Largest single-pass audio: the fixed 30 s encoder window. Whisper never
    /// transcribes more than 30 s in one pass; LongForm segments beyond that.
    public nonisolated var maxAudioSamples: Int { 30 * 16_000 }

    public init(modelURL: URL, piecesURL: URL) async throws {
        // piecesURL is the FullContextEngine protocol slot; Whisper is
        // self-contained (whisper.json + tokens.txt inside the asset).
        _ = piecesURL
        let cfg = try Self.loadConfig(modelURL: modelURL, locale: Locale(identifier: "en-US"))
        self.cfg = cfg

        do {
            if let cached = try AIModelCache.default.model(for: modelURL, options: specializationOptions()) {
                self.model = cached
            } else {
                self.model = try await AIModel.specialize(
                    contentsOf: modelURL, options: specializationOptions(),
                    cache: AIModelCache.default, cachePolicy: .persistent
                )
            }
        } catch {
            throw ASRError.modelLoadFailed("specialize(\(modelURL.path)): \(error)")
        }

        let names = try ModelBackend.assetFunctions(modelURL: modelURL).names
        self.unroll = Self.pickUnroll(names)
        self.hasLoop = Self.hasDecodeLoop(names)
        self.shortLoop = hasLoop ? Self.pickShortLoop(names) : nil
        if unroll == nil && !hasLoop {
            guard names.contains("whisper_encode") else { throw ASRError.missingFunction("whisper_encode") }
            guard names.contains("whisper_decode") else { throw ASRError.missingFunction("whisper_decode") }
        }
        self.available = names
        let pLen = cfg.isMultilingual ? 4 : 2
        self.prefillName = unroll.map { "whisper_prefill_p\(pLen)k\($0)" }.flatMap { names.contains($0) ? $0 : nil }

        let tokenizer = try WhisperTokenizer(
            tokensURL: modelURL.appendingPathComponent("tokens.txt"),
            specialTokenStart: cfg.specialStart)
        guard tokenizer.count == cfg.vocab else {
            throw ASRError.modelLoadFailed(
                "vocab mismatch: tokens.txt has \(tokenizer.count) pieces, "
                + "expected \(cfg.vocab) for Whisper — wrong asset / tokens.txt?")
        }
        self.tokenizer = tokenizer
        self.mel = WhisperMel(
            sampleRate: cfg.sampleRate, nMels: cfg.nMels, nFFT: cfg.nFFT,
            hop: cfg.hop, chunkSamples: cfg.chunkSamples)
    }

    /// Parse `whisper.json`. The language token defaults to the requested
    /// locale's language (falling back to `<|en|>`), matching Whisper's language
    /// prompt token; the model still auto-detects when primed with a mismatch.
    /// Resolve the decoder's language-prompt token for `lang` from the manifest's
    /// language map, falling back to `englishDefault`. Any resolved id that is
    /// not strictly above `eot` is treated as corrupt/aliased and also falls back:
    /// every real Whisper language token sits above eot, and a pre-fix manifest
    /// could map an out-of-checkpoint language (e.g. `<|yue|>`) to eot itself —
    /// priming the decoder with eot would stop it instantly.
    static func resolveLangToken(langs: [String: Int], lang: String, englishDefault: Int, eot: Int) -> Int {
        let token = langs[lang] ?? englishDefault
        return token > eot ? token : englishDefault
    }

    private static func loadConfig(modelURL: URL, locale: Locale) throws -> Config {
        let url = modelURL.appendingPathComponent("whisper.json")
        guard let data = try? Data(contentsOf: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (obj["format"] as? Int) == 1,
              let nMels = obj["n_mels"] as? Int,
              let melFrames = obj["mel_frames"] as? Int,
              let chunkSamples = obj["chunk_samples"] as? Int,
              let sampleRate = obj["sample_rate"] as? Int,
              let nFFT = obj["n_fft"] as? Int,
              let hop = obj["hop_length"] as? Int,
              let tEnc = obj["n_audio_ctx"] as? Int,
              let dModel = obj["d_model"] as? Int,
              let nLayers = obj["n_layer"] as? Int,
              let nHeads = obj["n_head"] as? Int,
              let vocab = obj["vocab_size"] as? Int,
              let maxCacheLen = obj["max_decode_tokens"] as? Int,
              let sot = obj["sot"] as? Int,
              let eot = obj["eot"] as? Int,
              let transcribe = obj["transcribe"] as? Int,
              let noTimestamps = obj["no_timestamps"] as? Int,
              let specialStart = obj["special_token_start"] as? Int
        else {
            throw ASRError.modelLoadFailed("missing/malformed whisper.json in \(modelURL.path)")
        }
        // Language prompt token: look up the locale's language in the map, else
        // the bundled English default.
        let langs = obj["languages"] as? [String: Int] ?? [:]
        let lang = locale.language.languageCode?.identifier ?? "en"
        let englishDefault = (obj["lang_en"] as? Int) ?? Int(sot) + 1
        let langToken = resolveLangToken(
            langs: langs, lang: lang, englishDefault: englishDefault, eot: eot)
        // English-only (`.en`) checkpoints were trained WITHOUT a language/task
        // token in the decoder prompt. The converter records which family this
        // asset is; assets that predate the field are multilingual (back-compat).
        let isMultilingual = (obj["is_multilingual"] as? Bool) ?? true
        return Config(
            nMels: nMels, melFrames: melFrames, chunkSamples: chunkSamples,
            sampleRate: sampleRate, nFFT: nFFT, hop: hop, tEnc: tEnc, dModel: dModel,
            nLayers: nLayers, nHeads: nHeads, headDim: dModel / nHeads, vocab: vocab,
            maxCacheLen: maxCacheLen, sot: Int32(sot), eot: Int32(eot),
            transcribe: Int32(transcribe), noTimestamps: Int32(noTimestamps),
            langToken: Int32(langToken), specialStart: specialStart,
            isMultilingual: isMultilingual, languages: langs, englishDefault: englishDefault)
    }

    /// The forced decoder prompt fed to prime the KV cache (consumed, never
    /// emitted). The two Whisper families were trained with DIFFERENT prompts:
    ///
    ///   - multilingual: `[sot, lang, transcribe, notimestamps]` — the language
    ///     token is resolved per-locale (see `resolveLangToken`).
    ///   - English-only (`.en`): `[sot, notimestamps]` — NO language, NO task
    ///     token. Priming a `.en` checkpoint with `<|en|><|transcribe|>` is
    ///     off-distribution and produces garbled or empty output.
    ///
    /// The multilingual branch is byte-identical to the pre-fix behavior, so the
    /// existing multilingual assets are unaffected.
    static func buildPrefix(
        sot: Int32, langToken: Int32, transcribe: Int32, noTimestamps: Int32,
        isMultilingual: Bool
    ) -> [Int32] {
        isMultilingual
            ? [sot, langToken, transcribe, noTimestamps]
            : [sot, noTimestamps]
    }

    /// v3 assets: `whisper_encode_kv` + `whisper_decode_loop` (preferred over the K-step path).
    static func hasDecodeLoop(_ names: Set<String>) -> Bool {
        names.contains(encodeKVName) && names.contains(decodeLoopName)
    }

    /// The smallest `whisper_decode_loop_m<M>` that has its continuation
    /// `whisper_decode_loop_c<M-1>`, or nil.
    static func pickShortLoop(_ names: Set<String>) -> (cap: Int, name: String, cont: String)? {
        names.compactMap { n -> Int? in
            guard n.hasPrefix(shortLoopPrefix) else { return nil }
            return Int(n.dropFirst(shortLoopPrefix.count))
        }.filter { $0 > 1 && names.contains("\(contLoopPrefix)\($0 - 1)") }.min()
            .map { ($0, "\(shortLoopPrefix)\($0)", "\(contLoopPrefix)\($0 - 1)") }
    }

    /// The v2 decoder's K: the largest `whisper_decode_k<K>` when
    /// `whisper_encode_kv` is also present, else nil (0.x asset).
    static func pickUnroll(_ names: Set<String>) -> Int? {
        guard names.contains(encodeKVName) else { return nil }
        return names.compactMap { n -> Int? in
            guard n.hasPrefix(decodeUnrolledPrefix) else { return nil }
            return Int(n.dropFirst(decodeUnrolledPrefix.count))
        }.filter { $0 > 0 }.max()
    }

    /// Load (and cache) a function by name — lazy so weight materialization is
    /// paid once. Awaits an in-flight prewarm load of the same name.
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

    /// Background-load the encoder + decoder so weight materialization overlaps
    /// audio capture. `VOIXFUL_PREWARM=0` disables.
    public func prewarm() {
        guard ProcessInfo.processInfo.environment["VOIXFUL_PREWARM"] != "0" else { return }
        let model = self.model
        let names = hasLoop ? [Self.encodeKVName] + (shortLoop.map { [$0.name, $0.cont] } ?? [Self.decodeLoopName])
            : unroll.map { [Self.encodeKVName, "\(Self.decodeUnrolledPrefix)\($0)"] + (prefillName.map { [$0] } ?? []) }
            ?? ["whisper_encode", "whisper_decode"]
        for name in names
        where available.contains(name) && loaded[name] == nil && pending[name] == nil {
            pending[name] = Task.detached(priority: .userInitiated) {  // on the path to the next pass (utility is I/O-throttled in a background host)
                (try? model.loadFunction(named: name)) ?? nil
            }
        }
    }

    /// One transcription at a time (see SerialGate's engine rule). No per-call
    /// decode state lives on the actor (K/V caches are call-local, `WhisperMel`
    /// is immutable) — only the lazy `loaded`/`pending` function tables — so
    /// this gate is for uniformity: no double function loads, no concurrent
    /// runs of one `InferenceFunction`, and a cancelled (superseded) pass
    /// leaves before doing any work.
    private let transcribeGate = SerialGate()

    public func transcribe(audio: [Float]) async throws -> Transcript {
        try await transcribeGate.withLock { try await transcribeLocked(audio: audio, langToken: cfg.langToken) }
    }

    /// Transcribe with an explicit Whisper language code (`"de"`, `"ja"`, …) in
    /// the prompt instead of the engine's default `<|en|>` — multilingual
    /// checkpoints only (`.en` ones ignore it); unknown codes fall back to
    /// English. Not wired to the transcriber's locale (the Whisper façade
    /// advertises en-US); parity tooling uses it.
    public func transcribe(audio: [Float], language: String) async throws -> Transcript {
        let token = Int32(Self.resolveLangToken(
            langs: cfg.languages, lang: language, englishDefault: cfg.englishDefault, eot: Int(cfg.eot)))
        return try await transcribeGate.withLock { try await transcribeLocked(audio: audio, langToken: token) }
    }

    private func transcribeLocked(audio: [Float], langToken: Int32) async throws -> Transcript {
        let t0 = CFAbsoluteTimeGetCurrent()

        // Mel -> fixed [1, nMels, melFrames] (30 s window, pad/trim in-front-end).
        let melFlat = mel.logMel(samples: audio)  // [nMels × melFrames]
        var melND = NDArray(shape: [1, cfg.nMels, cfg.melFrames], scalarType: .float32)
        var melMV = melND.mutableView(as: Float.self)
        melMV.withUnsafeMutablePointer { ptr, _, _ in
            melFlat.withUnsafeBufferPointer { src in
                ptr.update(from: src.baseAddress!, count: cfg.nMels * cfg.melFrames)
            }
        }
        let tMel = CFAbsoluteTimeGetCurrent()

        if hasLoop {
            let encode = try await fn(Self.encodeKVName)
            try Task.checkCancellation()
            var out = try await encode.run(inputs: ["input_features": melND], states: InferenceFunction.MutableViews())
            guard let crossK = out.remove("cross_k")?.ndArray, let crossV = out.remove("cross_v")?.ndArray else {
                throw ASRError.missingOutput("cross_k/cross_v")
            }
            let tEnc = CFAbsoluteTimeGetCurrent()
            try Task.checkCancellation()
            let emitted = try await decodeLoopPass(crossK: crossK, crossV: crossV, langToken: langToken)
            if Self.traceDecode {
                let tDec = CFAbsoluteTimeGetCurrent()
                FileHandle.standardError.write(Data(String(
                    format: "[whisper/timing] audio=%.1fs | mel=%.1fms encode=%.1fms decode=%.1fms (%d tokens, loop)\n",
                    Double(audio.count) / 16_000, (tMel - t0) * 1000, (tEnc - tMel) * 1000,
                    (tDec - tEnc) * 1000, emitted.count).utf8))
            }
            return Transcript(text: tokenizer.decode(emitted), segments: [], language: nil)
        }

        if let k = unroll {
            let encode = try await fn(Self.encodeKVName)
            try Task.checkCancellation()
            var out = try await encode.run(inputs: ["input_features": melND], states: InferenceFunction.MutableViews())
            guard let crossK = out.remove("cross_k")?.ndArray, let crossV = out.remove("cross_v")?.ndArray else {
                throw ASRError.missingOutput("cross_k/cross_v")
            }
            let tEnc = CFAbsoluteTimeGetCurrent()
            try Task.checkCancellation()
            let prefill: InferenceFunction? = if let prefillName { try await fn(prefillName) } else { nil }
            let emitted = try await decodeUnrolled(
                try await fn("\(Self.decodeUnrolledPrefix)\(k)"), k: k, prefill: prefill,
                crossK: crossK, crossV: crossV, langToken: langToken)
            if Self.traceDecode {
                let tDec = CFAbsoluteTimeGetCurrent()
                FileHandle.standardError.write(Data(String(
                    format: "[whisper/timing] audio=%.1fs | mel=%.1fms encode=%.1fms decode=%.1fms (%d tokens, k=%d)\n",
                    Double(audio.count) / 16_000, (tMel - t0) * 1000, (tEnc - tMel) * 1000,
                    (tDec - tEnc) * 1000, emitted.count, k).utf8))
            }
            return Transcript(text: tokenizer.decode(emitted), segments: [], language: nil)
        }

        // Encode once -> [1, tEnc, dModel].
        let encode = try await fn("whisper_encode")
        try Task.checkCancellation()   // superseded during mel: skip the (uninterruptible) encode
        var encOut = try await encode.run(
            inputs: ["input_features": melND],
            states: InferenceFunction.MutableViews())
        guard let enc = encOut.remove("encoder_hidden_states")?.ndArray else {
            throw ASRError.missingOutput("encoder_hidden_states")
        }
        let tEnc = CFAbsoluteTimeGetCurrent()
        // A superseded pass (cancelled while encoding) stops here instead of
        // decoding and holding the gate in front of the pass that replaced it.
        try Task.checkCancellation()

        let emitted = try await decode(step: try await fn("whisper_decode"), enc: enc, langToken: langToken)
        if Self.traceDecode {
            let tDec = CFAbsoluteTimeGetCurrent()
            let line = String(
                format: "[whisper/timing] audio=%.1fs | mel=%.0fms encode=%.0fms "
                    + "decode=%.0fms (%d tokens)\n",
                Double(audio.count) / 16_000, (tMel - t0) * 1000, (tEnc - tMel) * 1000,
                (tDec - tEnc) * 1000, emitted.count)
            FileHandle.standardError.write(Data(line.utf8))
        }
        return Transcript(text: tokenizer.decode(emitted), segments: [], language: nil)
    }

    /// Greedy autoregressive decode with an external self-attention KV cache.
    /// Primed with the checkpoint's forced prefix (see `buildPrefix`): those
    /// tokens are fed to fill the cache but produce no text; generation then
    /// continues from the last prefix token until EOT.
    private func decode(step decodeFn: InferenceFunction, enc: NDArray, langToken: Int32) async throws -> [Int32] {
        let cacheShape = [cfg.nLayers, 1, cfg.nHeads, cfg.maxCacheLen, cfg.headDim]
        var kCache = NDArray(shape: cacheShape, scalarType: .float32)
        var vCache = NDArray(shape: cacheShape, scalarType: .float32)
        kCache.zeroFloat32()
        vCache.zeroFloat32()

        var selfMask = NDArray(shape: [1, 1, 1, cfg.maxCacheLen], scalarType: .float32)
        var inputND = NDArray(shape: [1, 1], scalarType: .int32)
        var posND = NDArray(shape: [1, 1], scalarType: .int32)

        // The forced prefix: consumed to prime the cache, never emitted. Built
        // from the checkpoint's family (`.en` checkpoints omit language + task).
        let prefix: [Int32] = Self.buildPrefix(
            sot: cfg.sot, langToken: langToken, transcribe: cfg.transcribe,
            noTimestamps: cfg.noTimestamps, isMultilingual: cfg.isMultilingual)

        var emitted: [Int32] = []
        var prev = prefix[0]
        var prefixIdx = 1  // next forced token to feed (prefix[0] already loaded)
        var hitEOS = false
        for pos in 0..<cfg.maxCacheLen {
            inputND.setInt32(at: 0, to: prev)
            posND.setInt32(at: 0, to: Int32(pos))
            // Causal self-attention mask: attend to cache positions 0...pos.
            var selfMV = selfMask.mutableView(as: Float.self)
            selfMV.withUnsafeMutablePointer { ptr, _, _ in
                for j in 0..<cfg.maxCacheLen { ptr[j] = j <= pos ? 0 : Self.maskNeg }
            }

            var out = try await decodeFn.run(
                inputs: [
                    "input_id": inputND, "position_id": posND,
                    "encoder_hidden_states": enc,
                    "self_attention_mask": selfMask,
                    "k_cache": kCache, "v_cache": vCache,
                ],
                states: InferenceFunction.MutableViews()
            )
            guard let logits = out.remove("logits")?.ndArray,
                  let kOut = out.remove("k_cache_out")?.ndArray,
                  let vOut = out.remove("v_cache_out")?.ndArray else {
                throw ASRError.missingOutput("whisper_decode outputs")
            }
            kCache = kOut
            vCache = vOut

            // Still inside the forced prefix: keep feeding it, ignore the logits.
            if prefixIdx < prefix.count {
                prev = prefix[prefixIdx]
                prefixIdx += 1
                continue
            }

            // Greedy over text tokens only; stop when EOT outscores them (never
            // emit a special/timestamp token — we primed <|notimestamps|>).
            let next = argmaxText(logits)
            let eotV = logitValue(logits, at: Int(cfg.eot))
            if Self.traceDecode {
                FileHandle.standardError.write(Data("[whisper] pos=\(pos) tok=\(next)\n".utf8))
            }
            if eotV >= next.value { hitEOS = true; break }
            emitted.append(next.id)
            prev = next.id
        }
        if !hitEOS {
            FileHandle.standardError.write(Data((
                "[whisper] warning: hit the \(cfg.maxCacheLen)-token decode limit without EOT — "
                + "transcript is likely TRUNCATED (30 s chunk exceeds the token budget).\n").utf8))
        }
        return emitted
    }

    /// v2 decode: K greedy steps per `whisper_decode_k<K>` dispatch. The fp16
    /// self-attention cache [L,H,M,D] lives on the host; each dispatch reads
    /// rows < pos and returns its K new rows, copied in at pos. Step j feeds the
    /// known token for position pos + j while there is one (the forced prompt)
    /// and its own previous choice otherwise, so the prompt and the first
    /// generated tokens share a dispatch. Same prompt, greedy rule and position
    /// cap as `decode` (tokens[j] predicts position pos + j + 1; the last one
    /// emitted is predicted at position M - 1).
    private func decodeUnrolled(
        _ decodeFn: InferenceFunction, k: Int, prefill: InferenceFunction?, crossK: NDArray, crossV: NDArray,
        langToken: Int32
    ) async throws -> [Int32] {
        let m = cfg.maxCacheLen
        let shape = [cfg.nLayers, cfg.nHeads, m, cfg.headDim]
        var kCache = NDArray(shape: shape, scalarType: .float16)
        var vCache = NDArray(shape: shape, scalarType: .float16)
        kCache.zeroFloat16()
        vCache.zeroFloat16()
        var seq = Self.buildPrefix(
            sot: cfg.sot, langToken: langToken, transcribe: cfg.transcribe,
            noTimestamps: cfg.noTimestamps, isMultilingual: cfg.isMultilingual)
        var emitted: [Int32] = []
        var toksND = NDArray(shape: [k], scalarType: .int32)
        var nfND = NDArray(shape: [1], scalarType: .int32)
        var posND = NDArray(shape: [1], scalarType: .int32)
        var pos = 0
        let planes = cfg.nLayers * cfg.nHeads
        // Prefill (`whisper_prefill_p<P>k<K>`): the prompt in one parallel pass
        // plus K steps; K + 1 tokens and the cache rows for positions 0 ..< P + K.
        if let prefill, seq.count + k <= m {
            var promptND = NDArray(shape: [seq.count], scalarType: .int32)
            var pv = promptND.mutableView(as: Int32.self)
            pv.withUnsafeMutablePointer { p, _, _ in for (j, t) in seq.enumerated() { p[j] = t } }
            var out = try await prefill.run(
                inputs: ["toks": promptND, "cross_k": crossK, "cross_v": crossV],
                states: InferenceFunction.MutableViews())
            guard let tokens = out.remove("tokens")?.ndArray,
                  let newK = out.remove("new_k")?.ndArray,
                  let newV = out.remove("new_v")?.ndArray else {
                throw ASRError.missingOutput("prefill tokens/new_k/new_v")
            }
            let rows = newK.shape[2]
            Self.writeRows(newK, into: &kCache, at: 0, rows: rows, k: rows, planes: planes,
                           headDim: cfg.headDim, seqLen: m)
            Self.writeRows(newV, into: &vCache, at: 0, rows: rows, k: rows, planes: planes,
                           headDim: cfg.headDim, seqLen: m)
            let n = tokens.shape[0]
            let produced: [Int32] = tokens.view(as: Int32.self).withUnsafePointer { p, _, _ in (0..<n).map { p[$0] } }
            if Self.traceDecode {
                FileHandle.standardError.write(Data("[whisper] prefill tokens=\(produced)\n".utf8))
            }
            // produced[j] is predicted at position P - 1 + j; the last one is the
            // next dispatch's input (its row is not cached yet).
            for t in produced {
                if t == cfg.eot { return emitted }
                seq.append(t)
                emitted.append(t)
            }
            pos = rows
        }
        while pos < m {
            try Task.checkCancellation()
            let nf = min(seq.count - pos, k)
            var tv = toksND.mutableView(as: Int32.self)
            tv.withUnsafeMutablePointer { p, _, _ in for j in 0..<k { p[j] = j < nf ? seq[pos + j] : 0 } }
            nfND.setInt32(at: 0, to: Int32(nf))
            posND.setInt32(at: 0, to: Int32(pos))
            var out = try await decodeFn.run(
                inputs: ["toks": toksND, "nforced": nfND, "pos": posND, "cross_k": crossK, "cross_v": crossV,
                         "k_cache": kCache, "v_cache": vCache],
                states: InferenceFunction.MutableViews())
            guard let tokens = out.remove("tokens")?.ndArray,
                  let newK = out.remove("new_k")?.ndArray,
                  let newV = out.remove("new_v")?.ndArray else {
                throw ASRError.missingOutput("tokens/new_k/new_v")
            }
            let rows = min(k, m - pos)
            Self.writeRows(newK, into: &kCache, at: pos, rows: rows, k: k, planes: planes,
                           headDim: cfg.headDim, seqLen: m)
            Self.writeRows(newV, into: &vCache, at: pos, rows: rows, k: k, planes: planes,
                           headDim: cfg.headDim, seqLen: m)
            let produced: [Int32] = tokens.view(as: Int32.self).withUnsafePointer { p, _, _ in (0..<k).map { p[$0] } }
            if Self.traceDecode {
                FileHandle.standardError.write(Data("[whisper] pos=\(pos) nf=\(nf) tokens=\(produced)\n".utf8))
            }
            // Generated tokens start where the known sequence ends (j = nf - 1).
            if pos + nf == seq.count {
                for j in (nf - 1)..<k {
                    if pos + j >= m { return emitted }
                    let t = produced[j]
                    if t == cfg.eot { return emitted }
                    seq.append(t)
                    emitted.append(t)
                }
            }
            pos += k
        }
        FileHandle.standardError.write(Data((
            "[whisper] warning: hit the \(m)-token decode limit without EOT — "
            + "transcript is likely TRUNCATED (30 s chunk exceeds the token budget).\n").utf8))
        return emitted
    }

    /// v3 decode: the whole greedy decode in ONE `whisper_decode_loop` dispatch — an
    /// in-graph while loop (encoded once, iterated on the GPU) that feeds seq[i] at
    /// position i, writes its greedy choice to seq[i + 1] once i + 1 >= nforced (the
    /// prompt length), and stops after choosing <|endoftext|> or at i == limit.
    /// Same prompt, greedy rule and position cap as `decode` / `decodeUnrolled`.
    /// One greedy pass with the loop functions: the right-sized loop first (v4 assets),
    /// continued at full size when it fills up; else the full-size loop.
    private func decodeLoopPass(crossK: NDArray, crossV: NDArray, langToken: Int32) async throws -> [Int32] {
        let m = cfg.maxCacheLen
        let prompt = Self.buildPrefix(
            sot: cfg.sot, langToken: langToken, transcribe: cfg.transcribe,
            noTimestamps: cfg.noTimestamps, isMultilingual: cfg.isMultilingual)
        var seq = prompt
        var r: (seq: [Int32], n: Int)
        if let short = shortLoop, short.cap < m {
            r = try await runLoop(try await fn(short.name), cap: short.cap, seq: seq, nforced: prompt.count,
                                  crossK: crossK, crossV: crossV)
            if let done = Self.emitted(r.seq, n: r.n, cap: short.cap, promptCount: prompt.count, eot: cfg.eot) {
                return done
            }
            // filled up without <|endoftext|>: positions 0 ..< cap are decided (cap - 1 is the
            // pending choice); the full-size loop prefills 0 ..< cap - 1 and goes on from cap - 1
            seq = Array(r.seq[0..<short.cap])
            if Self.traceDecode {
                FileHandle.standardError.write(Data("[whisper] loop m\(short.cap) full -> \(short.cont)\n".utf8))
            }
            r = try await runLoop(try await fn(short.cont), cap: m, seq: seq, nforced: short.cap,
                                  crossK: crossK, crossV: crossV)
        } else {
            r = try await runLoop(try await fn(Self.decodeLoopName), cap: m, seq: seq, nforced: prompt.count,
                                  crossK: crossK, crossV: crossV)
        }
        if let done = Self.emitted(r.seq, n: r.n, cap: m, promptCount: prompt.count, eot: cfg.eot) { return done }
        FileHandle.standardError.write(Data((
            "[whisper] warning: hit the \(m)-token decode limit without EOT — "
            + "transcript is likely TRUNCATED (30 s chunk exceeds the token budget).\n").utf8))
        return Array(r.seq[prompt.count...min(r.n, m - 1)])
    }

    /// The generated tokens of a loop pass when it ended on <|endoftext|>, else nil.
    /// seq[n] is the last choice (step n - 1); generated tokens start at seq[promptCount].
    static func emitted(_ seq: [Int32], n: Int, cap: Int, promptCount: Int, eot: Int32) -> [Int32]? {
        guard n < cap else { return nil }
        var out: [Int32] = []
        for j in promptCount...min(n, cap - 1) {
            if seq[j] == eot { return out }
            out.append(seq[j])
        }
        return nil
    }

    /// Run one loop function: seq0 = `seq` zero-padded to `cap`, limit = cap - 1.
    private func runLoop(
        _ loopFn: InferenceFunction, cap: Int, seq: [Int32], nforced: Int, crossK: NDArray, crossV: NDArray
    ) async throws -> (seq: [Int32], n: Int) {
        var seqND = NDArray(shape: [cap], scalarType: .int32)
        var sv = seqND.mutableView(as: Int32.self)
        sv.withUnsafeMutablePointer { p, _, _ in for j in 0..<cap { p[j] = j < seq.count ? seq[j] : 0 } }
        var nfND = NDArray(shape: [1], scalarType: .int32)
        nfND.setInt32(at: 0, to: Int32(nforced))
        var limitND = NDArray(shape: [1], scalarType: .int32)
        limitND.setInt32(at: 0, to: Int32(cap - 1))
        var out = try await loopFn.run(
            inputs: ["seq0": seqND, "nforced": nfND, "limit": limitND, "cross_k": crossK, "cross_v": crossV],
            states: InferenceFunction.MutableViews())
        guard let seqOut = out.remove("seq")?.ndArray, let nND = out.remove("n")?.ndArray else {
            throw ASRError.missingOutput("seq/n")
        }
        let n = Int(nND.view(as: Int32.self).withUnsafePointer { p, _, _ in p[0] })
        let toks = seqOut.view(as: Int32.self).withUnsafePointer { p, _, _ in Array(UnsafeBufferPointer(start: p, count: cap)) }
        if Self.traceDecode {
            FileHandle.standardError.write(Data("[whisper] loop cap=\(cap) n=\(n)\n".utf8))
        }
        return (toks, n)
    }

    /// Copy `rows` new fp16 cache rows ([L·H, K, D]) into the cache ([L·H, S, D]) at `pos`.
    static func writeRows(_ src: NDArray, into dst: inout NDArray, at pos: Int, rows: Int, k: Int,
                          planes: Int, headDim: Int, seqLen: Int) {
        let rowBytes = headDim * 2
        src.rawView().withUnsafeBytes { sp, _, _ in
            dst.mutableRawView().withUnsafeMutableBytes { dp, _, _ in
                for plane in 0..<planes {
                    (dp + (plane * seqLen + pos) * rowBytes).copyMemory(
                        from: sp + plane * k * rowBytes, byteCount: rows * rowBytes)
                }
            }
        }
    }

    /// Argmax over the text/byte token range `[0, specialStart)` — excludes all
    /// special/language/timestamp tokens so greedy decode emits only real text.
    private func argmaxText(_ logits: NDArray) -> (id: Int32, value: Float) {
        var maxV: Float = -.infinity
        var maxI: vDSP_Length = 0
        logits.view(as: Float.self).withUnsafePointer { ptr, _, _ in
            vDSP_maxvi(ptr, 1, &maxV, &maxI, vDSP_Length(cfg.specialStart))
        }
        return (Int32(maxI), maxV)
    }

    private func logitValue(_ logits: NDArray, at index: Int) -> Float {
        logits.view(as: Float.self).withUnsafePointer { ptr, _, _ in ptr[index] }
    }
}
