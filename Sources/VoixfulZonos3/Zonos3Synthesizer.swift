// VoixfulZonos3 — ZONOS3-Mini (Zyphra) behind the model-agnostic `Synthesizing`
// contract. One warm engine per instance; requests are serialized by the engine
// (one generation at a time), each streamed as 44.1 kHz chunks.
//
// ZONOS3-specific knobs (sampling details, the raw speaking-rate bucket, a frame
// cap) are `Zonos3Options`, taken by the overloads on this type only.
//
// Speed: generation runs at about 0.2–0.3× real time on an M5 Pro (GPU, warm), so a
// consumer that plays chunks as they arrive never runs dry after the first one.

import Foundation
import VoixfulEngine
import VoixfulSynthesis

/// ZONOS3-only synthesis settings. nil fields keep the asset's defaults (upstream `registries/generation.json`).
public struct Zonos3Options: Sendable, Hashable {
    /// Keep the k most likely codes per codebook (≥ 1).
    public var topK: Int?
    /// Nucleus mass, in (0, 1].
    public var topP: Double?
    /// Drop codes below this fraction of the most likely one's probability, in [0, 1).
    public var minP: Double?
    /// Divides positive / multiplies negative logits of recently generated codes (> 0; 1 = off).
    public var repetitionPenalty: Double?
    /// Generated rows the repetition penalty looks back over (≥ 0).
    public var repetitionWindow: Int?
    /// Leading codebooks the repetition penalty applies to (0…10).
    public var repetitionCodebooks: Int?
    /// The raw speaking-rate condition bucket, 0 (slowest) … 29 (fastest); overrides `SynthesisOptions.rate`.
    public var rateBucket: Int?
    /// Upper bound on generated rows per sentence (15 per second, ≥ 1), counted from the speech onset (a take's
    /// silent lead-in is not counted) and including the 9 rows the codebook delay pattern needs to complete the last
    /// frame — so `maxFrames: N` allows about N − 9 frames of speech. A take that reaches end-of-audio still
    /// generates its 10-row tail past the bound. Tightens the engine's own length cap, never loosens it; a stop
    /// here is silent (not an error).
    public var maxFrames: Int?

    public init(topK: Int? = nil, topP: Double? = nil, minP: Double? = nil, repetitionPenalty: Double? = nil,
                repetitionWindow: Int? = nil, repetitionCodebooks: Int? = nil, rateBucket: Int? = nil,
                maxFrames: Int? = nil) {
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.repetitionWindow = repetitionWindow
        self.repetitionCodebooks = repetitionCodebooks
        self.rateBucket = rateBucket
        self.maxFrames = maxFrames
    }
}

public final class Zonos3Synthesizer: Synthesizing, @unchecked Sendable {
    public let modelName = "ZONOS3-Mini"
    public let voices: [SynthesisVoice]
    public let supportedLocales: [Locale]
    public let sampleRate: Double
    private let engine: Zonos3Engine
    private let lock = NSLock()
    private var running: [UUID: @Sendable () -> Void] = [:]

    public init(modelURL: URL) async throws {
        do {
            engine = try await Zonos3Engine(modelURL: modelURL)
        } catch let e as Zonos3OutdatedAssetError {
            throw SynthesisError(.unsupportedModel, e.message)
        } catch {
            throw SynthesisError(.engine, "could not load \(modelURL.lastPathComponent): \(error)")
        }
        let cfg = engine.config
        voices = Self.voices(cfg)
        supportedLocales = Self.locales(cfg)
        sampleRate = Double(cfg.sampleRate)
    }

    /// The stock voices of the asset at `modelURL`, read from its sidecar without loading the model.
    public static func voices(modelURL: URL) throws -> [SynthesisVoice] {
        do {
            return voices(try Zonos3Config.load(modelURL: modelURL))
        } catch let e as Zonos3OutdatedAssetError {
            throw SynthesisError(.unsupportedModel, e.message)
        }
    }

    static func voices(_ cfg: Zonos3Config) -> [SynthesisVoice] {
        cfg.voices.map { SynthesisVoice(id: $0.name, name: $0.name, language: $0.language, style: $0.style, gender: $0.gender) }
    }

    /// The upstream request languages, as BCP-47 (en_us -> en-US, cmn -> zh).
    static func locales(_ cfg: Zonos3Config) -> [Locale] {
        cfg.languages.map { Locale(identifier: bcp47(upstream: $0.code)) }
    }

    static func bcp47(upstream code: String) -> String {
        switch code {
        case "cmn": return "zh"
        default:
            let parts = code.split(separator: "_")
            return parts.count == 2 ? "\(parts[0])-\(parts[1].uppercased())" : code
        }
    }

    public func prewarm() async throws {
        do { try await engine.prewarm() } catch { throw Self.map(error) }
    }

    // MARK: - requests

    /// Speaking rate (UTF-8 bytes per second) that `SynthesisOptions.rate == 1` maps to: the median of the
    /// training speech — the middle edge of the asset's `speaking_rate` condition buckets (they are quantiles), ≈ 15.2
    /// for ZONOS3-Mini. So rate 1.0 lands on the middle of the bucket range: bucket 15 of 0…29 (an even count has two
    /// middle buckets; the median edge opens the upper one).
    public var typicalBytesPerSecond: Double { Self.typicalBytesPerSecond(edges: engine.config.conditions.edges["speaking_rate"] ?? []) }

    static func typicalBytesPerSecond(edges: [Double]) -> Double {
        edges.isEmpty ? 15 : edges[edges.count / 2]
    }

    /// The speaking-rate bucket a relative `rate` maps to: the bucket of `rate × typicalBytesPerSecond`.
    public func rateBucket(for rate: Double) -> Int { Self.rateBucket(for: rate, config: engine.config) }

    static func rateBucket(for rate: Double, config: Zonos3Config) -> Int {
        rateBucket(for: rate, edges: config.conditions.edges["speaking_rate"] ?? [])
    }

    static func rateBucket(for rate: Double, edges: [Double]) -> Int {
        Zonos3Prompt.bucket(of: rate * typicalBytesPerSecond(edges: edges), edges: edges)
    }

    /// Validate everything and build the engine request (one path for `synthesize` and `synthesizeWithStats`).
    func makeRequest(_ text: String, options: SynthesisOptions, zonos: Zonos3Options) throws -> Zonos3Request {
        try options.validate()
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw SynthesisError(.emptyText, "nothing to synthesize")
        }
        let selection = try selectVoice(for: options)
        guard let index = voices.firstIndex(where: { $0.id == selection.voice.id }) else {
            throw SynthesisError(.unknownVoice, "unknown voice '\(selection.voice.id)'")
        }
        let (sampling, bucket) = try Self.resolve(options: options, zonos: zonos, config: engine.config)
        return Zonos3Request(text: text, voice: index, speakingRateBucket: bucket,
                             seed: options.seed ?? UInt64.random(in: 0..<(1 << 31)), sampling: sampling,
                             maxFrames: zonos.maxFrames)
    }

    /// The sampling parameters and speaking-rate bucket for a request: the asset's defaults overridden by the
    /// options, every override range-checked (`SynthesisError.invalidOption`).
    static func resolve(options: SynthesisOptions, zonos: Zonos3Options,
                        config cfg: Zonos3Config) throws -> (Zonos3SamplingParams, Int?) {
        try options.validate()
        var sampling = Zonos3SamplingParams(
            temperature: cfg.sampling.temperature, topK: cfg.sampling.topk, topP: cfg.sampling.topP,
            minP: cfg.sampling.minP, repetitionPenalty: cfg.sampling.repetitionPenalty,
            repetitionWindow: cfg.sampling.repetitionWindow, repetitionCodebooks: cfg.sampling.repetitionCodebooks)
        func invalid(_ m: String) -> SynthesisError { SynthesisError(.invalidOption, m) }
        if let t = options.temperature { sampling.temperature = t }
        if let k = zonos.topK { guard k >= 1 else { throw invalid("topK must be >= 1, got \(k)") }; sampling.topK = k }
        if let p = zonos.topP {
            guard p > 0 && p <= 1 else { throw invalid("topP must be in (0, 1], got \(p)") }
            sampling.topP = p
        }
        if let m = zonos.minP {
            guard m >= 0 && m < 1 else { throw invalid("minP must be in [0, 1), got \(m)") }
            sampling.minP = m
        }
        if let r = zonos.repetitionPenalty {
            guard r.isFinite && r > 0 else { throw invalid("repetitionPenalty must be > 0, got \(r)") }
            sampling.repetitionPenalty = r
        }
        if let w = zonos.repetitionWindow {
            guard w >= 0 else { throw invalid("repetitionWindow must be >= 0, got \(w)") }
            sampling.repetitionWindow = w
        }
        if let c = zonos.repetitionCodebooks {
            guard c >= 0 && c <= cfg.nCodebooks else { throw invalid("repetitionCodebooks must be in 0...\(cfg.nCodebooks), got \(c)") }
            sampling.repetitionCodebooks = c
        }
        if let m = zonos.maxFrames, m < 1 { throw invalid("maxFrames must be >= 1, got \(m)") }
        var bucket: Int? = nil
        if let b = zonos.rateBucket {
            let count = cfg.conditions.names.firstIndex(of: "speaking_rate").map { cfg.conditions.bucketCounts[$0] } ?? 0
            guard b >= 0 && b < count else { throw invalid("rate bucket must be in 0...\(count - 1), got \(b)") }
            bucket = b
        } else if let r = options.rate {
            bucket = rateBucket(for: r, config: cfg)
        }
        return (sampling, bucket)
    }

    /// Engine errors as `SynthesisError` (cancellation passes through).
    static func map(_ error: Error) -> Error {
        switch error {
        case is CancellationError, is SynthesisError: return error
        case let e as Zonos3IncompleteError: return SynthesisError(.incomplete, e.description)
        case let e as Zonos3NoSpeechError: return SynthesisError(.noSpeech, e.description)
        case let e as Zonos3OutdatedAssetError: return SynthesisError(.unsupportedModel, e.message)
        case ASRError.invalidInput(let m): return SynthesisError(.invalidOption, m)
        default: return SynthesisError(.engine, String(describing: error))
        }
    }

    // MARK: - synthesis

    public func synthesize(_ text: String, options: SynthesisOptions) -> AsyncThrowingStream<AudioChunk, Error> {
        synthesize(text, options: options, zonos: Zonos3Options())
    }

    /// `synthesize` with ZONOS3-specific settings.
    public func synthesize(_ text: String, options: SynthesisOptions,
                           zonos: Zonos3Options) -> AsyncThrowingStream<AudioChunk, Error> {
        let (stream, cont) = AsyncThrowingStream<AudioChunk, Error>.makeStream()
        let request: Zonos3Request
        do {
            request = try makeRequest(text, options: options, zonos: zonos)
        } catch {
            cont.finish(throwing: error)
            return stream
        }
        let rate = sampleRate
        let engine = self.engine
        let id = UUID()
        // Register the task under the lock it unregisters itself under, before it can run to completion: `forget`
        // cannot precede `remember`.
        let task: Task<Void, Never> = lock.withLock {
            let t = Task { [weak self] in
                do {
                    _ = try await engine.synthesize(request) { pcm in
                        cont.yield(AudioChunk(samples: pcm, sampleRate: rate))
                    }
                    cont.finish()
                } catch {
                    cont.finish(throwing: Self.map(error))
                }
                self?.forget(id)
            }
            running[id] = { t.cancel() }
            return t
        }
        cont.onTermination = { @Sendable _ in task.cancel() }
        return stream
    }

    /// One request with its generation statistics (time to first audio, real-time factor, …) — for tools and
    /// tests. Same request path, defaults and seed behaviour as `synthesize`; cancelled by `cancel()` or by
    /// cancelling the calling task (throws `CancellationError`).
    public func synthesizeWithStats(_ text: String, options: SynthesisOptions = .init(),
                                    zonos: Zonos3Options = .init(),
                                    onChunk: @escaping @Sendable (AudioChunk) -> Void) async throws -> Zonos3Stats {
        let request = try makeRequest(text, options: options, zonos: zonos)
        let rate = sampleRate
        let engine = self.engine
        let id = UUID()
        let task: Task<Zonos3Stats, Error> = lock.withLock {
            let t = Task {
                try await engine.synthesize(request) { pcm in onChunk(AudioChunk(samples: pcm, sampleRate: rate)) }
            }
            running[id] = { t.cancel() }
            return t
        }
        defer { forget(id) }
        do {
            return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
        } catch {
            throw Self.map(error)
        }
    }

    public func cancel() async {
        let cancels: [@Sendable () -> Void] = lock.withLock { Array(running.values) }
        cancels.forEach { $0() }
    }

    private func forget(_ id: UUID) { lock.withLock { running[id] = nil } }
}
