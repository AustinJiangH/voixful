// VoixfulSynthesis — the model-agnostic text-to-speech contract (sibling of
// VoixfulSpeech, the transcription core). No model or Core AI dependency:
// concrete synthesizers (e.g. `Zonos3Synthesizer` in VoixfulZonos3) conform to
// `Synthesizing`, so apps drive any TTS backend the same way.
//
//   let tts: any Synthesizing = try await Zonos3Synthesizer(modelURL: url)
//   for try await chunk in tts.synthesize("Hello there.", voice: tts.voices.first, locale: nil, options: .init()) {
//       player.schedule(chunk.samples, sampleRate: chunk.sampleRate)
//   }

import Foundation

/// A stock voice a synthesizer ships.
public struct SynthesisVoice: Sendable, Hashable, Identifiable, CustomStringConvertible {
    /// Stable identifier (the upstream voice name for ZONOS3, e.g. "Wyatt").
    public let id: String
    public let name: String
    /// The voice's language (BCP-47, e.g. "en", "de", "zh").
    public let language: String
    /// Free-form style tag ("American", "announcer", …); empty when none.
    public let style: String
    /// "male" / "female" / "" when unknown.
    public let gender: String

    public init(id: String, name: String, language: String, style: String, gender: String) {
        self.id = id
        self.name = name
        self.language = language
        self.style = style
        self.gender = gender
    }

    public var description: String {
        [name, language, style.isEmpty ? nil : style, gender.isEmpty ? nil : gender]
            .compactMap { $0 }.joined(separator: " · ")
    }
}

/// One chunk of synthesized audio: mono float PCM in [-1, 1].
public struct AudioChunk: Sendable, Equatable {
    public let samples: [Float]
    public let sampleRate: Double

    public init(samples: [Float], sampleRate: Double) {
        self.samples = samples
        self.sampleRate = sampleRate
    }

    public var duration: Double { Double(samples.count) / sampleRate }
}

/// Speaking rate as the model's conditioning understands it.
public enum SpeakingRate: Sendable, Equatable {
    /// Let the model choose (the default).
    case automatic
    /// A raw model bucket (ZONOS3: 0 = slowest … 29 = fastest).
    case bucket(Int)
    /// A target rate in UTF-8 bytes of text per second (ZONOS3's unit; ~14 is typical speech).
    case bytesPerSecond(Double)
}

/// Per-request synthesis options. `nil` fields take the backend's defaults.
public struct SynthesisOptions: Sendable, Equatable {
    /// Seed for the sampler; the same seed + text + voice reproduces the take on the same asset.
    public var seed: UInt64?
    public var speakingRate: SpeakingRate
    public var temperature: Double?
    public var topK: Int?
    public var topP: Double?
    public var repetitionPenalty: Double?
    /// Upper bound on generated frames per text segment (ZONOS3: 15 frames per second of audio).
    public var maxFrames: Int?

    public init(seed: UInt64? = nil, speakingRate: SpeakingRate = .automatic, temperature: Double? = nil,
                topK: Int? = nil, topP: Double? = nil, repetitionPenalty: Double? = nil, maxFrames: Int? = nil) {
        self.seed = seed
        self.speakingRate = speakingRate
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
        self.maxFrames = maxFrames
    }
}

public enum SynthesisError: Error, Sendable, CustomStringConvertible {
    case unknownVoice(String)
    case unsupportedLocale(String)
    case emptyText
    case engine(String)

    public var description: String {
        switch self {
        case .unknownVoice(let v): return "unknown voice '\(v)'"
        case .unsupportedLocale(let l): return "unsupported locale '\(l)'"
        case .emptyText: return "nothing to synthesize"
        case .engine(let e): return e
        }
    }
}

/// A module that turns text into speech.
public protocol Synthesizing: Sendable {
    /// Human-readable model name, e.g. "ZONOS3-Mini".
    var modelName: String { get }
    /// Stock voices.
    var voices: [SynthesisVoice] { get }
    /// Locales the model speaks (text in other languages may still work; this is the trained set).
    var supportedLocales: [Locale] { get }
    /// Output sample rate (Hz).
    var sampleRate: Double { get }

    /// Load / warm every graph now instead of on the first request.
    func prewarm() async throws

    /// Synthesize `text`. Chunks arrive as soon as they are final (streaming); the stream finishes after the
    /// last one. Terminating the stream (or cancelling the consuming task) stops generation.
    /// `voice` nil = the first voice matching `locale` (else the first voice).
    func synthesize(_ text: String, voice: SynthesisVoice?, locale: Locale?,
                    options: SynthesisOptions) -> AsyncThrowingStream<AudioChunk, Error>

    /// Stop any in-flight synthesis.
    func cancel() async
}

extension Synthesizing {
    /// The voice for `locale` when none is given: the first stock voice whose language matches the locale's
    /// language code, else the first voice.
    public func defaultVoice(for locale: Locale?) -> SynthesisVoice? {
        if let code = locale?.language.languageCode?.identifier,
           let v = voices.first(where: { $0.language == code }) { return v }
        return voices.first
    }

    /// Look a stock voice up by id / name (case-insensitive).
    public func voice(named name: String) -> SynthesisVoice? {
        voices.first { $0.id.caseInsensitiveCompare(name) == .orderedSame || $0.name.caseInsensitiveCompare(name) == .orderedSame }
    }

    /// Synthesize the whole text and return it as one buffer.
    public func synthesizeAll(_ text: String, voice: SynthesisVoice? = nil, locale: Locale? = nil,
                              options: SynthesisOptions = .init()) async throws -> AudioChunk {
        var samples: [Float] = []
        for try await c in synthesize(text, voice: voice, locale: locale, options: options) { samples += c.samples }
        return AudioChunk(samples: samples, sampleRate: sampleRate)
    }
}

/// 16-bit PCM WAV encoding of mono float audio (clipped to [-1, 1]).
public enum WAVEncoder {
    public static func data(samples: [Float], sampleRate: Int) -> Data {
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let bytes = samples.count * 2
        d.append(contentsOf: Array("RIFF".utf8)); u32(UInt32(36 + bytes))
        d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(16); u16(1); u16(1)
        u32(UInt32(sampleRate)); u32(UInt32(sampleRate * 2)); u16(2); u16(16)
        d.append(contentsOf: Array("data".utf8)); u32(UInt32(bytes))
        var pcm = [Int16](repeating: 0, count: samples.count)
        for (i, s) in samples.enumerated() {
            let x = s.isNaN ? 0 : max(-1, min(1, s))
            pcm[i] = Int16((x * 32767).rounded(.toNearestOrEven))
        }
        pcm.withUnsafeBufferPointer { d.append(Data(buffer: $0)) }
        return d
    }
}
