// VoixfulSynthesis — the model-agnostic text-to-speech contract (sibling of
// VoixfulSpeech, the transcription core). No model or Core AI dependency:
// concrete synthesizers (e.g. `Zonos3Synthesizer` in VoixfulZonos3) conform to
// `Synthesizing`, so apps drive any TTS backend the same way.
//
//   let tts: any Synthesizing = try await Zonos3Synthesizer(modelURL: url)
//   for try await chunk in tts.synthesize("Hello there.", options: .init(locale: Locale(identifier: "en-US"))) {
//       player.schedule(chunk.samples, sampleRate: chunk.sampleRate)
//   }
//
// Types that will grow (error codes) are structs with static constants, not
// enums, so adding one is not a source break for consumers.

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

/// Per-request synthesis options, the same for every backend. `nil` fields take the model's defaults; model-specific
/// knobs (sampling details, raw condition buckets) live on the backend's own façade.
public struct SynthesisOptions: Sendable, Hashable {
    /// The voice; nil = the first stock voice for `locale` (else the model's default voice).
    public var voice: SynthesisVoice?
    /// The language of the text; must be one of the model's `supportedLocales` (by language) when given.
    public var locale: Locale?
    /// Sampler seed; the same seed + text + voice reproduces the take on the same asset. nil = random.
    public var seed: UInt64?
    /// Sampling temperature (≥ 0; 0 = greedy). nil = the model's default.
    public var temperature: Double?
    /// Speaking rate relative to the model's typical speech (1.0 = typical, 0.8 = slower, 1.25 = faster; > 0).
    /// nil = the model's choice. How a backend maps it, and how closely the model follows it, is model-specific.
    public var rate: Double?

    public init(voice: SynthesisVoice? = nil, locale: Locale? = nil, seed: UInt64? = nil, temperature: Double? = nil,
                rate: Double? = nil) {
        self.voice = voice
        self.locale = locale
        self.seed = seed
        self.temperature = temperature
        self.rate = rate
    }

    /// Throws `SynthesisError.invalidOption` for a non-positive / non-finite rate or a negative / non-finite
    /// temperature.
    public func validate() throws {
        if let r = rate, !(r.isFinite && r > 0) {
            throw SynthesisError(.invalidOption, "rate must be a positive multiplier (1.0 = typical speech), got \(r)")
        }
        if let t = temperature, !(t.isFinite && t >= 0) {
            throw SynthesisError(.invalidOption, "temperature must be >= 0, got \(t)")
        }
    }
}

/// A synthesis failure: a stable `code` to branch on and a human-readable `message`.
public struct SynthesisError: Error, Sendable, Equatable, LocalizedError, CustomStringConvertible {
    /// Error codes. A struct with static constants (not an enum): new codes can be added without breaking
    /// consumers' switches.
    public struct Code: RawRepresentable, Hashable, Sendable, CustomStringConvertible {
        public let rawValue: String
        public init(rawValue: String) { self.rawValue = rawValue }
        public var description: String { rawValue }

        /// The requested voice is not one of the model's stock voices.
        public static let unknownVoice = Code(rawValue: "unknownVoice")
        /// The requested locale's language is not one the model speaks.
        public static let unsupportedLocale = Code(rawValue: "unsupportedLocale")
        /// The text has nothing to speak.
        public static let emptyText = Code(rawValue: "emptyText")
        /// An option is out of range (rate, temperature, a backend-specific setting).
        public static let invalidOption = Code(rawValue: "invalidOption")
        /// The model ran out of frames before finishing the text: the audio delivered is truncated.
        public static let incomplete = Code(rawValue: "incomplete")
        /// Part of the text produced no speech (every attempt was silent), or the text has nothing speakable (only
        /// punctuation / symbols). The message names the text; audio for the text before it has been delivered.
        public static let noSpeech = Code(rawValue: "noSpeech")
        /// The file is not a text-to-speech model this package can load.
        public static let unsupportedModel = Code(rawValue: "unsupportedModel")
        /// The engine failed (model load, inference).
        public static let engine = Code(rawValue: "engine")
    }

    public let code: Code
    public let message: String

    public init(_ code: Code, _ message: String) {
        self.code = code
        self.message = message
    }

    public var errorDescription: String? { message }
    public var description: String { message }
}

/// A module that turns text into speech.
public protocol Synthesizing: Sendable {
    /// Human-readable model name, e.g. "ZONOS3-Mini".
    var modelName: String { get }
    /// Stock voices; the first is the model's default voice.
    var voices: [SynthesisVoice] { get }
    /// Locales the model speaks (by language). Requests with another language throw `unsupportedLocale`.
    var supportedLocales: [Locale] { get }
    /// Output sample rate (Hz).
    var sampleRate: Double { get }

    /// Load / warm every graph now instead of on the first request.
    func prewarm() async throws

    /// Synthesize `text`. Chunks arrive as soon as they are final (streaming); the stream finishes after the last
    /// one, or throws a `SynthesisError` (invalid options, unknown voice, unsupported locale, empty text — before
    /// any audio; `incomplete`, `noSpeech` — after the audio produced so far).
    ///
    /// The stream buffers without bound: a backend that generates faster than real time (see its documentation)
    /// stays ahead of a consumer that plays chunks as they arrive, and a consumer that does not consume at all holds
    /// the whole utterance in memory. Terminating the stream (dropping it, breaking out of the loop, or cancelling
    /// the consuming task) cancels the generation.
    func synthesize(_ text: String, options: SynthesisOptions) -> AsyncThrowingStream<AudioChunk, Error>

    /// Stop every in-flight synthesis started on this instance.
    func cancel() async
}

/// How `Synthesizing.selectVoice(for:)` picked the voice.
public struct VoiceSelection: Sendable, Equatable {
    public struct Reason: RawRepresentable, Hashable, Sendable {
        public let rawValue: String
        public init(rawValue: String) { self.rawValue = rawValue }

        /// The options named it.
        public static let requested = Reason(rawValue: "requested")
        /// The first stock voice of the requested locale's language.
        public static let localeMatch = Reason(rawValue: "localeMatch")
        /// The requested locale has no stock voice of its own: the model's default voice reads it.
        public static let defaultForUnmatchedLocale = Reason(rawValue: "defaultForUnmatchedLocale")
        /// No voice and no locale given: the model's default voice.
        public static let modelDefault = Reason(rawValue: "modelDefault")
    }

    public let voice: SynthesisVoice
    public let reason: Reason

    public init(voice: SynthesisVoice, reason: Reason) {
        self.voice = voice
        self.reason = reason
    }
}

extension Synthesizing {
    /// The voice a request with `options` uses, and why. Throws `unknownVoice` for a voice that is not a stock
    /// voice and `unsupportedLocale` (listing the supported languages) for a locale the model does not speak.
    public func selectVoice(for options: SynthesisOptions) throws -> VoiceSelection {
        if let locale = options.locale { try requireSupported(locale) }
        if let v = options.voice {
            guard let match = voices.first(where: { $0.id == v.id }) else {
                throw SynthesisError(.unknownVoice, "unknown voice '\(v.id)'; available: "
                                     + voices.map(\.name).joined(separator: ", "))
            }
            return VoiceSelection(voice: match, reason: .requested)
        }
        guard let first = voices.first else { throw SynthesisError(.engine, "\(modelName) has no voices") }
        guard let code = options.locale?.language.languageCode?.identifier else {
            return VoiceSelection(voice: first, reason: .modelDefault)
        }
        if let v = voices.first(where: { $0.language == code }) { return VoiceSelection(voice: v, reason: .localeMatch) }
        return VoiceSelection(voice: first, reason: .defaultForUnmatchedLocale)
    }

    /// Throws `unsupportedLocale` unless `locale`'s language is one of `supportedLocales`'.
    public func requireSupported(_ locale: Locale) throws {
        let code = locale.language.languageCode?.identifier
        let supported = supportedLocales.compactMap { $0.language.languageCode?.identifier }
        guard let code, supported.contains(code) else {
            var seen = Set<String>()
            let list = supportedLocales.map(\.identifier).filter { seen.insert($0).inserted }.joined(separator: ", ")
            throw SynthesisError(.unsupportedLocale,
                                 "\(modelName) does not speak '\(locale.identifier)'; supported: \(list)")
        }
    }

    /// Look a stock voice up by id / name (case-insensitive).
    public func voice(named name: String) -> SynthesisVoice? {
        voices.first { $0.id.caseInsensitiveCompare(name) == .orderedSame || $0.name.caseInsensitiveCompare(name) == .orderedSame }
    }

    /// Synthesize the whole text and return it as one buffer.
    public func synthesizeAll(_ text: String, options: SynthesisOptions = .init()) async throws -> AudioChunk {
        var samples: [Float] = []
        for try await c in synthesize(text, options: options) { samples += c.samples }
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
