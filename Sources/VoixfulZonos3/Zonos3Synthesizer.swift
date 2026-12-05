// VoixfulZonos3 — ZONOS3-Mini (Zyphra) behind the model-agnostic `Synthesizing`
// contract. One warm engine per instance; requests are serialized by the engine
// (one generation at a time), each streamed as 44.1 kHz chunks.

import Foundation
import VoixfulEngine
import VoixfulSynthesis

public final class Zonos3Synthesizer: Synthesizing, @unchecked Sendable {
    public let modelName = "ZONOS3-Mini"
    public let voices: [SynthesisVoice]
    public let supportedLocales: [Locale]
    public let sampleRate: Double
    private let engine: Zonos3Engine
    private let lock = NSLock()
    private var running: [UUID: Task<Void, Never>] = [:]

    public init(modelURL: URL) async throws {
        engine = try await Zonos3Engine(modelURL: modelURL)
        let cfg = engine.config
        voices = cfg.voices.map {
            SynthesisVoice(id: $0.name, name: $0.name, language: $0.language, style: $0.style, gender: $0.gender)
        }
        // the upstream request languages, as BCP-47 (en_us -> en-US, cmn -> zh)
        supportedLocales = cfg.languages.map { Locale(identifier: Self.bcp47(upstream: $0.code)) }
        sampleRate = Double(cfg.sampleRate)
    }

    static func bcp47(upstream code: String) -> String {
        switch code {
        case "cmn": return "zh"
        default:
            let parts = code.split(separator: "_")
            return parts.count == 2 ? "\(parts[0])-\(parts[1].uppercased())" : code
        }
    }

    public func prewarm() async throws { try await engine.prewarm() }

    public func synthesize(_ text: String, voice: SynthesisVoice?, locale: Locale?,
                           options: SynthesisOptions) -> AsyncThrowingStream<AudioChunk, Error> {
        let (stream, cont) = AsyncThrowingStream<AudioChunk, Error>.makeStream()
        let chosen = voice ?? defaultVoice(for: locale)
        guard let chosen, let index = voices.firstIndex(where: { $0.id == chosen.id }) else {
            cont.finish(throwing: SynthesisError.unknownVoice(voice?.id ?? "-"))
            return stream
        }
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            cont.finish(throwing: SynthesisError.emptyText)
            return stream
        }
        let cfg = engine.config
        var sampling = Zonos3SamplingParams(
            temperature: cfg.sampling.temperature, topK: cfg.sampling.topk, topP: cfg.sampling.topP,
            minP: cfg.sampling.minP, repetitionPenalty: cfg.sampling.repetitionPenalty,
            repetitionWindow: cfg.sampling.repetitionWindow, repetitionCodebooks: cfg.sampling.repetitionCodebooks)
        if let t = options.temperature { sampling.temperature = t }
        if let k = options.topK { sampling.topK = k }
        if let p = options.topP { sampling.topP = p }
        if let r = options.repetitionPenalty { sampling.repetitionPenalty = r }
        var bucket: Int? = nil
        switch options.speakingRate {
        case .automatic: bucket = nil
        case .bucket(let b): bucket = b
        case .bytesPerSecond(let v):
            bucket = Zonos3Prompt.bucket(of: v, edges: cfg.conditions.edges["speaking_rate"] ?? [])
        }
        let request = Zonos3Request(
            text: text, voice: index, speakingRateBucket: bucket,
            seed: options.seed ?? UInt64.random(in: 0..<(1 << 31)), sampling: sampling, maxFrames: options.maxFrames)
        let rate = sampleRate
        let engine = self.engine
        let id = UUID()
        let task = Task { [weak self] in
            do {
                _ = try await engine.synthesize(request) { pcm in
                    cont.yield(AudioChunk(samples: pcm, sampleRate: rate))
                }
                cont.finish()
            } catch {
                cont.finish(throwing: error is CancellationError ? CancellationError() : error)
            }
            self?.forget(id)
        }
        remember(id, task)
        cont.onTermination = { @Sendable _ in task.cancel() }
        return stream
    }

    /// Generation statistics of one request (time to first audio, real-time factor, …) — for tools and tests.
    public func synthesizeWithStats(_ text: String, voice: SynthesisVoice, options: SynthesisOptions,
                                    onChunk: @escaping @Sendable (AudioChunk) -> Void) async throws -> Zonos3Stats {
        guard let index = voices.firstIndex(where: { $0.id == voice.id }) else {
            throw SynthesisError.unknownVoice(voice.id)
        }
        let cfg = engine.config
        var sampling = Zonos3SamplingParams.upstream
        sampling.temperature = options.temperature ?? cfg.sampling.temperature
        if let k = options.topK { sampling.topK = k }
        if let p = options.topP { sampling.topP = p }
        if let r = options.repetitionPenalty { sampling.repetitionPenalty = r }
        var bucket: Int? = nil
        if case .bucket(let b) = options.speakingRate { bucket = b }
        if case .bytesPerSecond(let v) = options.speakingRate {
            bucket = Zonos3Prompt.bucket(of: v, edges: cfg.conditions.edges["speaking_rate"] ?? [])
        }
        let rate = sampleRate
        return try await engine.synthesize(Zonos3Request(
            text: text, voice: index, speakingRateBucket: bucket, seed: options.seed ?? 0, sampling: sampling,
            maxFrames: options.maxFrames)) { pcm in onChunk(AudioChunk(samples: pcm, sampleRate: rate)) }
    }

    public func cancel() async {
        let tasks: [Task<Void, Never>] = lock.withLock { Array(running.values) }
        tasks.forEach { $0.cancel() }
    }

    private func remember(_ id: UUID, _ t: Task<Void, Never>) { lock.withLock { running[id] = t } }
    private func forget(_ id: UUID) { lock.withLock { running[id] = nil } }
}
