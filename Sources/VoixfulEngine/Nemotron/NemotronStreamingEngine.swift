// Phase F — Public NemotronStreamingEngine actor.
//
// The package's single public entry point for streaming transcription. Owns
// the four sessions (encoder, prediction, joiner, mel extractor + tokenizer)
// and the small per-utterance buffers that glue them together.
//
// Public API — exactly four methods:
//
//   public init(modelURL: URL, language: Language = .enUS, chunkSize: ChunkSize = .ms320) async throws
//   public func start() async
//   public func feed(_ samples: [Float]) async throws -> [PartialHypothesis]
//   public func finish() async throws -> Transcript
//
// No other methods are public. Internal state (mel/audio buffers, emitted
// token accumulator, the language one-hot NDArray) is accessible only via
// these four entry points so callers can't accidentally desync the cache
// state across the four sessions (anti-pattern).
//
// Lifecycle:
//   1. `init(...)` loads the `.aimodel` once, builds the four sessions and
//      the mel extractor + tokenizer. Constructs the language one-hot NDArray
//      once per session (immutable for the session's lifetime).
//   2. `start()` resets all four sessions and the mel extractor to a fresh
//      utterance state. Idempotent: calling it twice in a row has the same
//      effect as calling it once.
//   3. `feed(samples:)` appends raw 16 kHz mono samples to the audio buffer,
//      runs the mel extractor in streaming mode, and — once enough mel frames
//      are buffered to fill a chunk — calls the encoder, decoder, and tokenizer
//      to produce zero or more `PartialHypothesis` for this call.
//   4. `finish()` flushes any remaining audio / mel frames through one final
//      encoder pass with right-context padding, then returns the full
//      Transcript.
//
// Concurrency: every public entry point (`start`, `feed`, `finish`,
// `transcribe`) runs under one `SerialGate`, so each call is atomic with
// respect to the others even though the actor is reentrant — a `start()`
// (e.g. a resident model's next transcriber) can no longer reset the caches
// under an in-flight `feed`/`transcribe`, and two batch `transcribe`s can no
// longer interleave their resets and decodes. What the gate CANNOT do is keep
// a streaming session alive across another utterance: the engine holds ONE
// utterance's state, and `transcribe` (like `start`) begins a fresh one. So a
// batch `transcribe` issued between a session's `feed` calls ends that
// session; drive one utterance at a time per engine instance.
//
// chunkSize is stored at init; the encoder does NOT take it as an input
// (`att_context_size` is baked into the model — but if convert.py exports a
// dynamic-shape model per the open question, chunkSize only affects
// how many mel frames we accumulate before invoking the encoder).

import CoreAI
import Foundation

public actor NemotronStreamingEngine {
    // MARK: - Configuration

    /// Locale this session was constructed with. Drives the one-hot vector
    /// fed to the encoder on every call; immutable for the session's lifetime
    /// (re-instantiate for a different language).
    public let language: Language

    /// Chunk size this session was constructed with. Drives how many mel
    /// frames we accumulate before invoking the encoder; immutable for the
    /// session's lifetime.
    public let chunkSize: ChunkSize

    // MARK: - Sessions

    private let preprocess: PreprocessSession?
    /// 256-frame preprocessor variant; pairs with `encode_256` so the batch
    /// path halves its encoder invocations (each encode call re-streams the
    /// full 0.6B encoder weights — fewer, bigger chunks win on bandwidth).
    private let preprocess256: PreprocessSession?
    private let encoder: EncoderSession?
    /// v2 assets (NeMo chunk contract, see NemotronV2.swift); nil for legacy assets.
    private let v2: NemotronV2Runtime?
    /// The multi-function model handle, retained so the batch path can lazily
    /// open the canonical 128-frame window when the streaming window differs.
    private let model: AIModel
    /// Lazily-created canonical-window session for `transcribe(audio:)` —
    /// `preprocess_audio` emits fixed [1,128,128] mels, so batch always runs
    /// the 128-frame `encode` regardless of the streaming `ChunkSize`.
    private var batchEncoder: EncoderSession?
    private var batchEncoderName: String = ""
    private let prediction: PredictionSession
    private let joiner: JoinerSession
    private let decoder: GreedyRNNTDecoder
    private let melExtractor: MelExtractor
    private let tokenizer: Tokenizer

    // MARK: - Per-utterance state

    /// Raw audio samples awaiting mel extraction. Appended on each `feed(...)`
    /// call; drained by the streaming mel extractor (which keeps its own
    /// hop-overlap carryover, so we hand off complete frames to it and let it
    /// manage the inter-call overlap).
    ///
    /// VERIFY: whether passing audio through this intermediate buffer and ALSO
    /// letting `MelExtractor.extractStreaming` keep its own carryover is
    /// double-buffering. The Phase C review notes that the mel
    /// extractor's streaming carryover holds the windowSize-hopSize overlap
    /// (~240 samples). Phase 1 may simplify this to "audioBuffer holds
    /// nothing; pass directly to extractStreaming" once the mel extractor's
    /// streaming contract is locked in.
    private var audioBuffer: [Float] = []

    /// Mel frames accumulated since the last encoder call, in row-major
    /// `[nMels × T]` order matching `MelExtractor.extractStreaming(...)`'s
    /// return value. Drained when we have at least `chunkSize.totalFrames`
    /// frames available and the encoder runs.
    ///
    /// Stored as a flat `[Float]` rather than a 2D structure because that's
    /// what `MelExtractor` returns and what we need to repack into an
    /// `NDArray` of shape `[1, 128, T]` for the encoder. Keeping it flat
    /// avoids an extra copy/transpose on every feed.
    private var melBuffer: [Float] = []

    /// Number of frames currently sitting in `melBuffer`. Tracked separately
    /// because `melBuffer.count == nMels * melBufferFrames`.
    private var melBufferFrames: Int = 0

    /// All non-blank token ids emitted across this utterance, in emit order.
    /// Used to build the final `Transcript` text in `finish()`. The decoder
    /// also maintains its own accumulator (`GreedyRNNTDecoder.emittedTokens`);
    /// we duplicate here because the decoder's accumulator is private and
    /// `finish()` needs to detokenize the whole utterance.
    private var allEmittedTokens: [Int32] = []

    /// Wall-clock timestamp (CFAbsoluteTime seconds) when `start()` was last
    /// called. Used to compute `PartialHypothesis.timestamp`.
    private var sessionStartTime: TimeInterval = 0

    // MARK: - Immutable per-session inputs

    // MARK: - Mel preprocessor constants

    /// Mel bins. Mirrored from `MelExtractor`'s default (128).
    /// Stored locally so we don't `await` into the mel extractor actor every
    /// time we need to repack frames into the encoder's `[1, 128, T]` shape.
    private static let nMels: Int = 128

    /// Mel frames fed to the encoder per streaming chunk — the frame length of
    /// the encoder window program selected at init. Multi-window assets let
    /// `ChunkSize` pick a real cadence (e.g. `encode_32` -> 320 ms partials);
    /// single-window assets keep the historic 128-frame (1.28 s) cadence.
    private let encoderFramesPerChunk: Int

    // MARK: - Asset variant (English vs multilingual Nemotron 3.5)

    /// Shapes / blank id / language-prompt table from the asset's bundled
    /// `nemotron.json` (English defaults when absent).
    public let assetConfig: NemotronAssetConfig

    /// Multilingual assets: run with the `auto` prompt (the model detects the
    /// language and emits a `<xx-YY>` tag, surfaced in `Transcript.language`).
    public let autoDetectLanguage: Bool

    /// The `[128]` prompt one-hot fed as `lang_id` (multilingual assets only).
    private let langId: NDArray?

    // MARK: - Init

    /// Construct a `NemotronStreamingEngine` session.
    ///
    /// - Parameters:
    ///   - modelURL: Path to the `nemotron-streaming.aimodel` artifact
    ///     produced by `convert/nemotron-streaming/nemotron_convert/convert.py`. The vocabulary
    ///     file is expected as a sibling named `vocab.txt` (see VERIFY below).
    ///   - language: Target locale for transcription. Drives the prompt-kernel
    ///     language conditioning via a 128-dim one-hot vector.
    ///     Defaults to `.enUS`.
    ///   - chunkSize: Cache-aware streaming chunk size (the
    ///     "Chunk-size dial"). Defaults to `.ms320`.
    /// - Throws: `ASRError.modelLoadFailed` if the `.aimodel` cannot be
    ///   loaded; `ASRError.missingFunction` if any of the three required
    ///   inference functions ("encode", "predict_step", "join") are missing.
    ///   - autoDetectLanguage: Multilingual (Nemotron 3.5) assets only — use the
    ///     checkpoint's `auto` prompt instead of `language`'s. Ignored by the
    ///     English-only asset, which has no language prompt.
    public init(
        modelURL: URL,
        language: Language = .enUS,
        chunkSize: ChunkSize = .ms320,
        autoDetectLanguage: Bool = false
    ) async throws {
        self.language = language
        self.chunkSize = chunkSize

        // English vs multilingual asset: shapes, blank id and the language
        // prompt come from the bundled nemotron.json (English defaults if absent).
        let config = try NemotronAssetConfig.load(modelURL: modelURL)
        self.assetConfig = config
        if config.hasLanguagePrompt {
            let slot: Int
            if autoDetectLanguage {
                guard let auto = config.autoPromptSlot else {
                    throw ASRError.modelLoadFailed("asset has no 'auto' language prompt")
                }
                slot = auto
            } else {
                slot = try config.promptSlot(for: language)
            }
            self.langId = LangID.oneHot(slot: slot)
            self.autoDetectLanguage = autoDetectLanguage
        } else {
            self.langId = nil
            self.autoDetectLanguage = false
        }

        // Load the multi-function .aimodel exactly once. The three sessions
        // share this model instance; each one loads its named function.
        //
        // VERIFY: Core AI API surface — `AIModel(contentsOf:)` is the
        // model-loading initializer. Whether it's
        // `async throws` or `throws`-only is unconfirmed against Xcode 27 SDK;
        // the reference uses `try await AIModel(contentsOf:)` so we mirror that.
        // If the SDK turns out to be sync, remove the `await` here AND in
        // any error path that bridges to ASRError.modelLoadFailed.
        // Use AIModelCache with .persistent policy so the device-specific
        // specialization (the cold-start cost — measured at ~970ms on first
        // call, ~200ms warm) is reused across process launches. First launch
        // after install: ~1s. Every subsequent launch: ~200ms.
        let model: AIModel
        do {
            if let cached = try AIModelCache.default.model(for: modelURL, options: specializationOptions()) {
                model = cached
            } else {
                model = try await AIModel.specialize(
                    contentsOf: modelURL,
                    options: specializationOptions(),
                    cache: AIModelCache.default,
                    cachePolicy: .persistent
                )
            }
        } catch {
            throw ASRError.modelLoadFailed(
                "AIModel.specialize(contentsOf: \(modelURL.path)) failed: \(error)"
            )
        }

        // Build the three Core AI sessions in dependency order. EncoderSession
        // and PredictionSession each own state buffers; JoinerSession is
        // stateless. Any of these can throw `missingFunction` if the .aimodel
        // doesn't contain the named function — that error propagates here as-is.
        // Optional: the baked preprocessor (`preprocess_audio`) is only used by
        // the batch `transcribe(audio:)` path. The streaming `feed()` path uses
        // the Swift MelExtractor, so a model without the baked preprocessor can
        // still run streaming.
        self.preprocess = try? await PreprocessSession(model: model)
        self.preprocess256 = try? await PreprocessSession(model: model, frames: 256)

        // Pick the encoder window program for the requested ChunkSize.
        // `totalFrames` is in 80 ms encoder frames; the mel hop is 10 ms and
        // the subsampling stack folds 8 mel frames -> 1 encoder frame, so the
        // needed mel chunk is totalFrames*8. Choose the smallest exported
        // window that fits; single-window assets fall back to the canonical
        // 128-frame `encode` (the historic 1.28 s cadence).
        if config.isV2 {
            let rt = try NemotronV2Runtime(model: model, modelURL: modelURL, config: config,
                                           chunkSize: chunkSize, langId: langId)
            self.v2 = rt
            self.encoderFramesPerChunk = rt.streamWindow.melFrames
            self.encoder = nil
        } else {
            let names = (try? ModelBackend.assetFunctions(modelURL: modelURL).names) ?? ["encode"]
            var windows = encodeWindowNames(names)
            windows.append((frames: 128, name: "encode"))
            windows.sort { $0.frames < $1.frames }
            let wantMelFrames = chunkSize.totalFrames * 8
            let picked = windows.first { $0.frames >= wantMelFrames } ?? (frames: 128, name: "encode")
            self.encoderFramesPerChunk = picked.frames
            self.encoder = try await EncoderSession(
                model: model, functionName: picked.name, config: config, langId: langId)
            self.v2 = nil
        }
        self.model = model

        // VOIXFUL_COMPUTE_DECODE: place the tiny predict/join functions on a
        // different compute unit than the encoder via a second AIModel
        // instance (plain init — per-function specialization at loadFunction,
        // so the palettized encoder is never lowered for the pinned unit;
        // whole-asset specialize with a CPU pin fails on palette4 assets).
        var decodeModel = model
        if let opts = decodeSpecializationOptions() {
            do {
                decodeModel = try await AIModel(contentsOf: modelURL, options: opts)
            } catch {
                throw ASRError.modelLoadFailed(
                    "decode-model AIModel(contentsOf:) with VOIXFUL_COMPUTE_DECODE failed: \(error)")
            }
        }
        self.prediction = try await PredictionSession(model: decodeModel)
        self.joiner = try await JoinerSession(model: decodeModel)

        // Build the greedy RNN-T decoder. Holds references to prediction and
        // joiner sessions; does NOT hold the encoder (encoder outputs are
        // passed into `decode(encoderOutput:)`) — see GreedyRNNTDecoder.swift
        // header.
        self.decoder = GreedyRNNTDecoder(
            prediction: self.prediction,
            joiner: self.joiner,
            // CPU predict/join when the <asset>.transducer sidecar exists
            // (dump_transducer.py) — bypasses the per-dispatch floor.
            cpu: CPUTransducerDecoder(sidecarFor: modelURL),
            blankId: config.blankId
        )

        // Build the mel extractor with default settings (16 kHz, 128 mels,
        // 400-sample window, 160-sample hop, 512-point FFT, Slaney mel scale).
        self.melExtractor = MelExtractor()

        // Build the tokenizer. The vocab artifact is expected as a sibling of
        // the .aimodel file.
        //
        // VERIFY: vocab artifact convention. The distribution shape for the
        // SentencePiece vocab isn't locked in — it could be:
        //   1. A sibling `vocab.txt` (what we assume here)
        //   2. A sibling `tokenizer.model` (SentencePiece binary)
        //   3. Bundled inside the .aimodel as an asset (Core AI assets
        //      support side files per the WWDC 2026 "Integrate on-device AI
        //      models" session)
        // Phase 1 / Phase 6 pick the convention. If it changes, update both
        // the `convert/` packaging step AND this URL construction.
        // Prefer pieces.txt (SentencePiece pieces, ▁-prefixed) if present.
        // vocab.txt in the .nemo archive is BERT-WordPiece-style (##-prefixed)
        // and does NOT match the SP token IDs the model emits — using it
        // produces garbage like "##b".
        // Prefer pieces.txt bundled INSIDE the .aimodel (self-contained model),
        // then a sibling pieces.txt, then a sibling vocab.txt.
        let fm = FileManager.default
        let insidePieces = modelURL.appendingPathComponent("pieces.txt")
        let parentDir = modelURL.deletingLastPathComponent()
        let siblingPieces = parentDir.appendingPathComponent("pieces.txt")
        let vocabURL = fm.fileExists(atPath: insidePieces.path) ? insidePieces
            : fm.fileExists(atPath: siblingPieces.path) ? siblingPieces
            : parentDir.appendingPathComponent("vocab.txt")
        let tokenizer = try Tokenizer(vocabURL: vocabURL)
        // Fail loudly on a pieces.txt / asset mismatch (e.g. the English vocab
        // next to the multilingual asset) instead of detokenizing garbage.
        let pieceCount = await tokenizer.count
        if pieceCount > 0 && pieceCount != Int(config.blankId) {
            throw ASRError.modelLoadFailed(
                "vocab mismatch: \(vocabURL.lastPathComponent) has \(pieceCount) pieces, "
                + "asset expects \(config.blankId) (blank id)")
        }
        self.tokenizer = tokenizer
    }

    // MARK: - start

    /// Reset all session state to a fresh utterance.
    ///
    /// Calls `reset()` on the encoder, prediction, decoder, and mel extractor
    /// in one transaction — per the reset anti-pattern, all caches reset
    /// together, never partially. Also clears the per-utterance audio buffer,
    /// mel buffer, and emitted-token accumulator, and records the session
    /// start timestamp for partial-hypothesis time-stamping.
    ///
    /// Idempotent: calling twice in a row has the same effect as calling once.
    public func start() async {
        await gate.withLockIgnoringCancellation { await startLocked() }
    }

    /// Serializes `start`/`feed`/`finish`/`transcribe` (see the file header).
    /// The streaming calls ignore cancellation (they keep their pre-gate
    /// behavior: a reset must always happen); `transcribe` is cancellable.
    private let gate = SerialGate()

    private func startLocked() async {
        // Reset all four stateful components together. Order doesn't matter
        // (they don't observe each other's state during reset), but doing
        // them in this fixed order makes the call site easy to audit.
        await encoder?.reset()
        if let v2 { v2.resetHost(); await v2.encoder.reset() }
        await prediction.reset()
        await decoder.reset()
        await melExtractor.reset()

        // Joiner is stateless; no reset() to call (intentionally — see
        // JoinerSession.swift).

        // SOS warmup. Our exported predict_step was built with add_sos=False
        // (NeMo's predict signature). Without an explicit SOS step the
        // prediction LSTM starts at zeros and the first joiner call sees
        // pred_emb=zeros, biasing toward blank — which loses the first
        // ~0.5s of speech in every utterance. NeMo's reference inference
        // achieves SOS-conditioning via predict(add_sos=True); we simulate
        // it by feeding the blank id once. In blank-as-SOS RNN-T
        // predictors (which this checkpoint is), processing blank from a
        // fresh state produces exactly the SOS embedding.
        do {
            try await prediction.step(token: assetConfig.blankId)
        } catch {
            // If the SOS warmup fails, transcription degrades to "first
            // word(s) lost" — annoying but not crashing.
        }

        // Drop any partially-consumed audio / mel / token state from the
        // prior utterance.
        audioBuffer.removeAll(keepingCapacity: true)
        melBuffer.removeAll(keepingCapacity: true)
        melBufferFrames = 0
        allEmittedTokens.removeAll(keepingCapacity: true)

        // Stamp the session start. Used as the reference t=0 for
        // PartialHypothesis.timestamp.
        sessionStartTime = CFAbsoluteTimeGetCurrent()

        // Fresh per-utterance perf ledger (streaming path accumulates into it
        // across feed() calls; printed at finish() under NEMOTRON_TRACE).
        lastPerf = PerfCounters()
    }

    // MARK: - feed

    /// Feed raw 16 kHz mono `Float` samples to the session. Returns any
    /// partial hypotheses produced while consuming the provided samples.
    ///
    /// Buffering semantic:
    ///   - The provided samples are appended to an internal audio buffer.
    ///   - The mel extractor runs in streaming mode on the new audio and
    ///     appends frames to an internal mel buffer.
    ///   - While the mel buffer holds at least `chunkSize.totalFrames` frames,
    ///     we slice off one chunk's worth of frames, repack into an
    ///     `NDArray` of shape `[1, 128, T]`, and drive
    ///     `encoder.forward → decoder.decode → tokenizer.decode` to produce
    ///     one `PartialHypothesis`.
    ///
    /// The audio MUST be 16 kHz mono Float — this is the rate the mel
    /// preprocessor was tuned for. Sample-rate conversion,
    /// channel-down-mixing, and integer→float conversion happen in the
    /// caller (e.g., the CLI's AVAudioEngine plumbing in Phase 7).
    ///
    /// - Parameter samples: Raw audio samples in `[-1.0, 1.0]` range.
    /// - Returns: Zero or more `PartialHypothesis` produced by this call.
    ///   Empty if the call did not push enough audio to complete a chunk.
    /// - Throws: `ASRError.missingOutput` or session-specific errors if any
    ///   of the inference functions fail.
    public func feed(_ samples: [Float]) async throws -> [PartialHypothesis] {
        try await gate.withLockIgnoringCancellation { try await feedLocked(samples) }
    }

    private func feedLocked(_ samples: [Float]) async throws -> [PartialHypothesis] {
        if let v2 { return try await feedV2(samples, v2) }
        // Append the new audio to our buffer. The mel extractor manages its
        // own hop-overlap carryover, so we'll drain `audioBuffer` to it as
        // a single contiguous block per feed call.
        audioBuffer.append(contentsOf: samples)

        // Run the streaming mel extractor on whatever we have. Returns nil if
        // not enough samples for a full frame. Note: the mel extractor's
        // streaming carryover is INTERNAL — passing samples here once means
        // we should NOT re-pass them next call. So we drain `audioBuffer` to
        // the mel extractor and clear it.
        let newAudio = audioBuffer
        audioBuffer.removeAll(keepingCapacity: true)
        lastPerf.audioMs += Double(samples.count) / 16.0  // ms at 16 kHz

        let melStart = Date()
        if let newMelFrames = await melExtractor.extractStreaming(samples: newAudio) {
            // newMelFrames is row-major [nMels × T_new] flattened. Number of
            // frames = total elements / nMels.
            let newFrames = newMelFrames.count / Self.nMels
            // melBuffer is row-major [nMels × melBufferFrames]. We must
            // HORIZONTALLY concatenate the new [nMels × T_new] block — i.e.
            // append T_new columns to each of the nMels rows — NOT flat-append
            // (which interleaves the two blocks' rows and scrambles the mel
            // bins). Flat-append happened to work for a single feed() call
            // (one block, no prior data) but corrupted the layout on every
            // subsequent call, feeding the encoder garbage → blank tokens.
            if melBufferFrames == 0 {
                melBuffer = newMelFrames
                melBufferFrames = newFrames
            } else {
                let oldFrames = melBufferFrames
                let total = oldFrames + newFrames
                var merged = [Float](repeating: 0, count: Self.nMels * total)
                for m in 0..<Self.nMels {
                    let oldRow = m * oldFrames
                    let newRow = m * newFrames
                    let dstRow = m * total
                    for t in 0..<oldFrames { merged[dstRow + t] = melBuffer[oldRow + t] }
                    for t in 0..<newFrames { merged[dstRow + oldFrames + t] = newMelFrames[newRow + t] }
                }
                melBuffer = merged
                melBufferFrames = total
            }
        }

        lastPerf.preprocessMs += Date().timeIntervalSince(melStart) * 1000

        // Now consume as many chunks as we have. Each chunk needs
        // `chunkSize.totalFrames` mel frames.
        let framesPerChunk = encoderFramesPerChunk
        var partials: [PartialHypothesis] = []

        while melBufferFrames >= framesPerChunk {
            // Slice off the first `framesPerChunk` frames from melBuffer.
            //
            // Mel storage is row-major `[nMels × melBufferFrames]`. The
            // encoder wants `[1, 128, T]`. The repack is:
            //   chunkMel[1, m, t] = melBuffer[m * melBufferFrames + t]   for t in 0..<framesPerChunk
            //
            // We can NOT just take the first `framesPerChunk * nMels`
            // elements: that would be row-major with the wrong row stride
            // (melBufferFrames, not framesPerChunk).
            let chunkMel = sliceMelChunk(frames: framesPerChunk)

            // Drive one encoder call. The encoder updates its four cache
            // tensors in place via MutableViews.
            // Pass mel_length matching the chunk's frame count. The English-only
            // checkpoint takes (mel_chunk, mel_length); the multilingual variant
            // would also take a `lang_id` here.
            var melLength = NDArray(shape: [1], scalarType: .int32)
            melLength.setInt32(at: 0, to: Int32(framesPerChunk))
            let encStart = Date()
            let encOut = try await encoder!.forward(mel: chunkMel, melLength: melLength)
            lastPerf.encodeMs += Date().timeIntervalSince(encStart) * 1000

            // Drive the greedy decoder over the encoder output's time axis.
            // Returns just the tokens emitted by THIS decode call.
            let decStart = Date()
            let newTokens = try await decoder.decode(encoderOutput: encOut)
            lastPerf.decodeMs += Date().timeIntervalSince(decStart) * 1000
            lastPerf.chunkCount += 1

            // Track the utterance-wide accumulator for the final transcript.
            allEmittedTokens.append(contentsOf: newTokens)

            // Detokenize the utterance-so-far for the partial. We use the
            // full accumulator (not just newTokens) so the partial's `.text`
            // reads as a growing utterance, matching the "live captioning"
            // UX expectation of the partial-hypothesis API.
            //
            // VERIFY: PartialHypothesis API contract — it isn't pinned down
            // whether `text` is incremental ("new tokens only") or
            // cumulative ("utterance-so-far"). The current Phase D
            // PartialHypothesis doc-comment at Types.swift:43-49 says
            // "current best-effort transcription text", which reads as
            // cumulative. If the consumer expects incremental, change this
            // to `tokenizer.decode(tokens: newTokens, ...)` and update
            // Types.swift in lockstep.
            let detokStart = Date()
            let text = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
            lastPerf.detokMs += Date().timeIntervalSince(detokStart) * 1000

            // Stable-until-token: the right context for THIS chunk is
            // `chunkSize.attContextRight` frames; the tokens emitted at the
            // tail of `newTokens` may still be revised by the next chunk's
            // encoder pass once it sees that right context as "current".
            //
            // VERIFY: the stable/unstable split needs the chunk-aware
            // FastConformer's right-context semantics. The
            // right-context window is included in the chunk; whether THIS
            // call's emitted tokens at the right-context boundary can be
            // revised by the next call is an open question. Phase 7's
            // microphone demo will exercise this; a
            // conservative placeholder is to mark all tokens up to
            // `allEmittedTokens.count - newTokens.count` as stable.
            let stableUntil = allEmittedTokens.count - newTokens.count

            let now = CFAbsoluteTimeGetCurrent()
            partials.append(PartialHypothesis(
                text: text,
                stableUntilToken: stableUntil,
                timestamp: now - sessionStartTime
            ))
        }

        return partials
    }

    // MARK: - finish

    /// Close the utterance and return the final transcript.
    ///
    /// Flushes any remaining audio / mel frames through one final encoder
    /// pass — even if fewer than `chunkSize.totalFrames` mel frames are
    /// buffered, we right-context-pad the chunk with zeros and run the
    /// encoder so the decoder gets a chance to emit any pending tokens.
    ///
    /// Returns a `Transcript` whose `.text` is the detokenized full
    /// utterance, with one segment per non-blank token group (Phase F leaves
    /// segment time-alignment as a placeholder — single segment with the
    /// full text and total duration).
    ///
    /// Does NOT call `start()` internally; the caller drives the next
    /// utterance by calling `start()` again. This keeps the lifecycle
    /// explicit per the actor's documented contract.
    /// One-shot transcription for a complete recording. Bypasses the
    /// streaming mel path (no preemph-across-call carryover, no per-call
    /// reflect-pad gaps) by running the non-streaming `extract(samples:)` once
    /// on the whole audio buffer, then driving the encoder/decoder in
    /// 128-frame chunks. Use this for `voixful transcribe` where the audio
    /// length is known up front; for live mic use `feed(...)` + `finish()`.
    /// Per-stage wall-clock counters (ms). Populated by `transcribe(audio:)`
    /// every call. Reset on `start()`. Read by callers to print breakdowns.
    public struct PerfCounters: Sendable {
        public var preprocessMs: Double = 0
        public var encodeMs: Double = 0
        public var decodeMs: Double = 0
        public var copyMs: Double = 0
        public var detokMs: Double = 0
        public var chunkCount: Int = 0
        public var audioMs: Double = 0
    }
    public private(set) var lastPerf = PerfCounters()

    /// `NEMOTRON_TRACE=1` prints a per-utterance stage breakdown to stderr,
    /// mirroring `COHERE_TRACE` / `PARAKEET_TRACE`. Covers both the streaming
    /// path (accumulated across `feed()` calls, printed at `finish()`) and the
    /// batch `transcribe(audio:)` path.
    private static let trace = ProcessInfo.processInfo.environment["NEMOTRON_TRACE"] != nil

    private func printPerfTrace(path: String) {
        guard Self.trace else { return }
        let p = lastPerf
        let line = String(
            format: "[nemotron/timing] %@ audio=%.1fs | mel=%.0fms encode=%.0fms "
                + "decode=%.0fms detok=%.0fms copy=%.0fms (%d chunks)\n",
            path, p.audioMs / 1000, p.preprocessMs, p.encodeMs,
            p.decodeMs, p.detokMs, p.copyMs, p.chunkCount)
        FileHandle.standardError.write(Data(line.utf8))
    }

    /// Batch transcription. `chunkSize` (v2 assets): nil = the most accurate
    /// (1120 ms) tier with large multi-chunk windows; a smaller size streams the
    /// clip through that tier's chunks (what live dictation would produce).
    /// Legacy assets ignore it.
    public func transcribe(audio: [Float], warmup: Bool = true,
                           chunkSize: ChunkSize? = nil) async throws -> Transcript {
        try await gate.withLock {
            try await transcribeLocked(audio: audio, warmup: warmup, chunkSize: chunkSize)
        }
    }

    private func transcribeLocked(audio: [Float], warmup: Bool,
                                  chunkSize: ChunkSize? = nil) async throws -> Transcript {
        await startLocked()
        if let v2 { return try await transcribeV2(audio, v2, chunkSize: chunkSize) }
        var perf = PerfCounters()
        perf.audioMs = Double(audio.count) / 16.0  // ms (16 kHz)

        // Pair the largest available (preprocessor variant, encoder window):
        // 256-frame chunks halve encoder invocations vs the canonical 128.
        let pre: PreprocessSession
        let encoderName: String
        let framesPerChunk: Int
        // 256 is opt-in (VOIXFUL_BATCH_CHUNK=256): ~25% faster encode on the
        // 5.5 s fixture (160 -> ~120 ms) but bigger chunk steps cost mild
        // segmentation quirks at boundaries; batch defaults to quality.
        let want256 = ProcessInfo.processInfo.environment["VOIXFUL_BATCH_CHUNK"] == "256"
        if want256, let p256 = preprocess256 {
            pre = p256; encoderName = "encode_256"; framesPerChunk = 256
        } else if let p = preprocess {
            pre = p; encoderName = "encode"; framesPerChunk = 128
        } else {
            throw ASRError.missingFunction("preprocess_audio")
        }
        let chunkSamples = pre.chunkSamples
        let leftContext = PreprocessSession.leftContextSamples     // 512
        let inputSamples = pre.audioSamples
        let encoder: EncoderSession
        if framesPerChunk == encoderFramesPerChunk {
            encoder = self.encoder!
        } else {
            if batchEncoder == nil || batchEncoderName != encoderName {
                batchEncoder = try await EncoderSession(
                    model: model, functionName: encoderName, config: assetConfig, langId: langId)
                batchEncoderName = encoderName
            }
            await batchEncoder!.reset()
            encoder = batchEncoder!
        }

        // Prepend a chunk of silence to warm the encoder's cache. Costs ~30 ms
        // (one extra chunk of preprocess + encoder + decoder); recovers the
        // leading word that cold-cache eats. Set `warmup: false` to skip when
        // first-word accuracy is less important than minimal latency.
        let warmupChunks = warmup ? 1 : 0
        var workingAudio = [Float](repeating: 0, count: warmupChunks * chunkSamples)
        workingAudio.append(contentsOf: audio)
        let audio = workingAudio

        // Pre-allocate input buffers once.
        var audioND = NDArray(shape: [1, inputSamples], scalarType: .float32)
        var lengthND = NDArray(shape: [1], scalarType: .int32)
        lengthND.setInt32(at: 0, to: Int32(inputSamples))
        var melLength = NDArray(shape: [1], scalarType: .int32)
        melLength.setInt32(at: 0, to: Int32(framesPerChunk))

        // Fill `audioND` for the chunk starting at `chunkStart` (an offset
        // into `audio`). The first `leftContext` slots hold real samples
        // from `audio[chunkStart-leftContext..<chunkStart]` (the previous
        // chunk's tail) so the preprocessor doesn't have to reflect-pad
        // the chunk's start. For chunkStart < leftContext, the missing
        // prefix is zero-filled (matches silence-at-utterance-start).
        func runUpToEncoder(chunkStart: Int, realSamples: Int) async throws -> (NDArray, Double, Double, Double) {
            let cpyStart = Date()
            var av = audioND.mutableView(as: Float.self)
            av.withUnsafeMutablePointer { ptr, _, _ in
                audio.withUnsafeBufferPointer { src in
                    // Left context.
                    if chunkStart >= leftContext {
                        ptr.update(
                            from: src.baseAddress!.advanced(by: chunkStart - leftContext),
                            count: leftContext
                        )
                    } else {
                        let zeroPrefix = leftContext - chunkStart
                        ptr.update(repeating: 0, count: zeroPrefix)
                        if chunkStart > 0 {
                            ptr.advanced(by: zeroPrefix).update(
                                from: src.baseAddress!,
                                count: chunkStart
                            )
                        }
                    }
                    // Chunk audio.
                    ptr.advanced(by: leftContext).update(
                        from: src.baseAddress!.advanced(by: chunkStart),
                        count: realSamples
                    )
                }
                // Pad the right side with zeros if the last chunk is short.
                if realSamples < chunkSamples {
                    ptr.advanced(by: leftContext + realSamples).update(
                        repeating: 0, count: chunkSamples - realSamples
                    )
                }
            }
            let cpyMs = Date().timeIntervalSince(cpyStart) * 1000

            let preStart = Date()
            let mel = try await pre.extract(audio: audioND, length: lengthND)
            let preMs = Date().timeIntervalSince(preStart) * 1000

            let encStart = Date()
            let encOut = try await encoder.forward(mel: mel, melLength: melLength)
            let encMs = Date().timeIntervalSince(encStart) * 1000

            return (encOut, cpyMs, preMs, encMs)
        }

        // Walk the audio in chunks of `chunkSamples` stride.
        let totalChunks = (audio.count + chunkSamples - 1) / chunkSamples
        var currentEncOut: NDArray
        var currentTimings: (cpy: Double, pre: Double, enc: Double)
        do {
            let chunkEnd = min(chunkSamples, audio.count)
            let realSamples = chunkEnd - 0
            let (encOut, cpyMs, preMs, encMs) = try await runUpToEncoder(
                chunkStart: 0, realSamples: realSamples
            )
            currentEncOut = encOut
            currentTimings = (cpyMs, preMs, encMs)
        }

        for chunkIdx in 0..<totalChunks {
            // A superseded pass stops between chunks — here no look-ahead
            // encode is outstanding, so nothing keeps touching the encoder
            // caches after the gate is released.
            try Task.checkCancellation()
            let nextStart = (chunkIdx + 1) * chunkSamples
            let nextTask: Task<(NDArray, Double, Double, Double), Error>? = nextStart < audio.count
                ? Task {
                    let nextEnd = min(nextStart + chunkSamples, audio.count)
                    return try await runUpToEncoder(
                        chunkStart: nextStart, realSamples: nextEnd - nextStart
                    )
                }
                : nil

            // 4. Decoder for chunk N (Swift loop + many ANE joiner/predict calls).
            let decStart = Date()
            let newTokens: [Int32]
            do {
                newTokens = try await decoder.decode(encoderOutput: currentEncOut)
            } catch {
                // Drain the look-ahead encode before leaving the gate so it
                // can't run on the encoder caches under the next call.
                _ = try? await nextTask?.value
                throw error
            }
            perf.decodeMs += Date().timeIntervalSince(decStart) * 1000

            perf.copyMs += currentTimings.cpy
            perf.preprocessMs += currentTimings.pre
            perf.encodeMs += currentTimings.enc

            allEmittedTokens.append(contentsOf: newTokens)
            perf.chunkCount += 1

            // Wait for next chunk's encoder output.
            if let nextTask = nextTask {
                let (nextEncOut, cpyMs, preMs, encMs) = try await nextTask.value
                currentEncOut = nextEncOut
                currentTimings = (cpyMs, preMs, encMs)
            }
        }

        lastPerf = perf
        let detokStart = Date()
        let fullText = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
        lastPerf.detokMs += Date().timeIntervalSince(detokStart) * 1000
        printPerfTrace(path: "batch")
        let segment = Transcript.Segment(
            text: fullText,
            startTime: 0,
            endTime: Double(audio.count) / 16000.0
        )
        return Transcript(text: fullText, segments: [segment], language: await transcriptLanguage())
    }

    public func finish() async throws -> Transcript {
        try await gate.withLockIgnoringCancellation { try await finishLocked() }
    }

    private func finishLocked() async throws -> Transcript {
        if let v2 { return try await finishV2(v2) }
        // If we have any leftover mel frames (< framesPerChunk), pad them
        // with zeros to a full chunk and run the encoder one last time.
        //
        // VERIFY: right-context padding for the final chunk. The
        // right-context frames are part of the chunk; for the final
        // chunk we won't have future audio, so we pad with zeros (silence).
        // Whether this matches NeMo's reference end-of-utterance handling is
        // an open question — Phase 1 / Phase 5 WER eval will surface any
        // tail-token drift caused by this padding. If NeMo's reference uses
        // a different padding convention (e.g., reflect, or right-context
        // truncation with a shorter final chunk), match it here.
        let framesPerChunk = encoderFramesPerChunk
        if melBufferFrames > 0 && melBufferFrames < framesPerChunk {
            // Zero-pad the mel buffer in row-major order: each row m gets
            // (framesPerChunk - melBufferFrames) zeros appended after its
            // existing T frames.
            // Easiest to do by rebuilding the buffer with the new column count.
            var padded = [Float](repeating: 0, count: Self.nMels * framesPerChunk)
            for m in 0..<Self.nMels {
                for t in 0..<melBufferFrames {
                    padded[m * framesPerChunk + t] = melBuffer[m * melBufferFrames + t]
                }
                // The remaining columns [melBufferFrames..<framesPerChunk]
                // are already zero from the `repeating: 0` initializer.
            }
            melBuffer = padded
            melBufferFrames = framesPerChunk
        }

        // Drain whatever's left through the encoder. If melBufferFrames is
        // exactly 0, we skip — no audio left to process.
        if melBufferFrames >= framesPerChunk {
            let chunkMel = sliceMelChunk(frames: framesPerChunk)
            // Pass mel_length matching the chunk's frame count. The English-only
            // checkpoint takes (mel_chunk, mel_length); the multilingual variant
            // would also take a `lang_id` here.
            var melLength = NDArray(shape: [1], scalarType: .int32)
            melLength.setInt32(at: 0, to: Int32(framesPerChunk))
            let encStart = Date()
            let encOut = try await encoder!.forward(mel: chunkMel, melLength: melLength)
            lastPerf.encodeMs += Date().timeIntervalSince(encStart) * 1000
            let decStart = Date()
            let newTokens = try await decoder.decode(encoderOutput: encOut)
            lastPerf.decodeMs += Date().timeIntervalSince(decStart) * 1000
            lastPerf.chunkCount += 1
            allEmittedTokens.append(contentsOf: newTokens)
        }

        // Detokenize the full utterance. We strip lang tags by default in
        // the final transcript since callers requesting `finish()` expect
        // the clean text; the language is surfaced separately in
        // `Transcript.language`.
        let detokStart = Date()
        let fullText = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
        lastPerf.detokMs += Date().timeIntervalSince(detokStart) * 1000
        printPerfTrace(path: "stream")

        // Build a single placeholder segment spanning [0, now]. Per-token
        // time-aligned segments are a Phase F follow-up — the public shape
        // is already fixed (Types.swift `Transcript.Segment`) so callers
        // don't break when we wire it in.
        //
        // VERIFY: segment time-alignment. It isn't pinned down how
        // RNN-T greedy decoding tracks per-token timing; the natural
        // approach is to track the (t, chunk) coordinate at which each
        // non-blank was emitted in `GreedyRNNTDecoder.decode(...)` and
        // surface that here. Out of Phase F scope; flag for Phase 7.
        let now = CFAbsoluteTimeGetCurrent()
        let segment = Transcript.Segment(
            text: fullText,
            startTime: 0,
            endTime: now - sessionStartTime
        )

        return Transcript(
            text: fullText,
            segments: [segment],
            language: await transcriptLanguage()
        )
    }

    // MARK: - Private helpers

    /// `Transcript.language`: the configured locale, or — in auto mode — the
    /// language tag the model emitted (`"auto"` if it emitted none).
    private func transcriptLanguage() async -> String {
        guard autoDetectLanguage else { return language.rawValue }
        let detected = await tokenizer.lastLangTag(tokens: allEmittedTokens)
        if Self.trace {
            FileHandle.standardError.write(
                Data("[nemotron/lang] auto-detected: \(detected ?? "none")\n".utf8))
        }
        return detected ?? "auto"
    }

    /// Slice the first `frames` time-frames out of `melBuffer` and return
    /// them as an `NDArray` of shape `[1, 128, frames]`, then drop those
    /// frames from `melBuffer`.
    ///
    /// `melBuffer` is row-major `[nMels × melBufferFrames]`. The encoder
    /// wants `[batch=1, nMels=128, T=frames]`, also row-major. The repack:
    ///
    ///     chunkMel[0, m, t] = melBuffer[m * melBufferFrames + t]   for t in 0..<frames
    ///
    /// After repack, we rebuild `melBuffer` keeping only the columns
    /// `frames..<melBufferFrames` (those become the new column 0..<remaining).
    ///
    /// Precondition: `melBufferFrames >= frames`.
    private func sliceMelChunk(frames: Int) -> NDArray {
        precondition(
            melBufferFrames >= frames,
            "sliceMelChunk(frames: \(frames)) called with only \(melBufferFrames) frames buffered"
        )

        // Resolves the Phase-F VERIFY: SDK 27.0 uses
        // `mutableView(as:).withUnsafeMutablePointer { ptr, shape, strides in ... }`.
        // The closure takes (ptr, shape, strides) instead of a flat buffer; for a
        // contiguous row-major NDArray the same `m * frames + t` index math works
        // off `ptr`.
        var chunkMel = NDArray(shape: [1, Self.nMels, frames], scalarType: .float32)
        var chunkMelView = chunkMel.mutableView(as: Float.self)
        chunkMelView.withUnsafeMutablePointer { ptr, _, _ in
            for m in 0..<Self.nMels {
                for t in 0..<frames {
                    // Destination index: [0, m, t] in row-major [1, nMels, frames]
                    //   = m * frames + t
                    // Source index: [m, t] in row-major [nMels, melBufferFrames]
                    //   = m * melBufferFrames + t
                    ptr[m * frames + t] = melBuffer[m * melBufferFrames + t]
                }
            }
        }

        // Drop the consumed frames from melBuffer. Rebuild as row-major
        // [nMels × (melBufferFrames - frames)].
        let remaining = melBufferFrames - frames
        if remaining > 0 {
            var newBuffer = [Float](repeating: 0, count: Self.nMels * remaining)
            for m in 0..<Self.nMels {
                for t in 0..<remaining {
                    newBuffer[m * remaining + t] = melBuffer[m * melBufferFrames + (frames + t)]
                }
            }
            melBuffer = newBuffer
            melBufferFrames = remaining
        } else {
            melBuffer.removeAll(keepingCapacity: true)
            melBufferFrames = 0
        }

        return chunkMel
    }
}


// MARK: - v2 assets (NeMo chunk contract; see NemotronV2.swift)

extension NemotronStreamingEngine {
    private func runV2Chunk(_ v2: NemotronV2Runtime, window: NemotronAssetConfig.EncodeWindow,
                            final: Bool) async throws -> [Int32]? {
        let chunk: NemotronChunker.Chunk
        var name = window.name
        if v2.chunker.atStart, let first = v2.firstWindow(rightContext: window.rightContext) {
            guard let c = v2.chunker.nextFirst(melFrames: first.melFrames, final: final) else { return nil }
            chunk = c
            name = first.name
        } else {
            guard let c = v2.chunker.next(melFrames: window.melFrames, shift: window.shift, final: final)
            else { return nil }
            chunk = c
        }
        guard chunk.validOut > 0 else { return [] }
        let (mel, len) = NemotronV2Runtime.ndarray(chunk, nMels: Self.nMels)
        let t0 = Date()
        let enc = try await v2.encoder.forward(name, mel: mel, melLength: len)
        lastPerf.encodeMs += Date().timeIntervalSince(t0) * 1000
        let t1 = Date()
        let toks = try await decoder.decode(encoderOutput: enc, validFrames: chunk.validOut)
        lastPerf.decodeMs += Date().timeIntervalSince(t1) * 1000
        lastPerf.chunkCount += 1
        allEmittedTokens.append(contentsOf: toks)
        return toks
    }

    private func feedV2(_ samples: [Float], _ v2: NemotronV2Runtime) async throws -> [PartialHypothesis] {
        lastPerf.audioMs += Double(samples.count) / 16.0
        let t0 = Date()
        v2.chunker.append(v2.mel.push(samples))
        lastPerf.preprocessMs += Date().timeIntervalSince(t0) * 1000
        var partials: [PartialHypothesis] = []
        while let newTokens = try await runV2Chunk(v2, window: v2.streamWindow, final: false) {
            let text = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
            partials.append(PartialHypothesis(
                text: text,
                stableUntilToken: allEmittedTokens.count - newTokens.count,
                timestamp: CFAbsoluteTimeGetCurrent() - sessionStartTime))
        }
        return partials
    }

    private func finishV2(_ v2: NemotronV2Runtime) async throws -> Transcript {
        v2.chunker.append(v2.mel.finish())
        while try await runV2Chunk(v2, window: v2.streamWindow, final: true) != nil {}
        let text = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
        printPerfTrace(path: "stream")
        let segment = Transcript.Segment(text: text, startTime: 0,
                                         endTime: Double(v2.mel.framesOut) / 100.0)
        return Transcript(text: text, segments: [segment], language: await transcriptLanguage())
    }

    private func transcribeV2(_ audio: [Float], _ v2: NemotronV2Runtime,
                              chunkSize: ChunkSize?) async throws -> Transcript {
        var perf = PerfCounters()
        perf.audioMs = Double(audio.count) / 16.0
        let t0 = Date()
        v2.chunker.append(v2.mel.extractAll(audio))
        perf.preprocessMs = Date().timeIntervalSince(t0) * 1000
        lastPerf = perf
        let windows = v2.batchWindows(chunkSize: chunkSize)
        while v2.chunker.pendingFrames > 0 {
            try Task.checkCancellation()
            let rem = v2.chunker.pendingFrames
            let w = windows.first { $0.shift >= rem } ?? windows.last!
            _ = try await runV2Chunk(v2, window: w, final: true)
        }
        let text = await tokenizer.decode(tokens: allEmittedTokens, stripLangTags: true)
        printPerfTrace(path: "batch")
        let segment = Transcript.Segment(text: text, startTime: 0, endTime: Double(audio.count) / 16000.0)
        return Transcript(text: text, segments: [segment], language: await transcriptLanguage())
    }
}
