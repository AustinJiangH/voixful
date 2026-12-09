// Word timestamps for full-context engines (opt-in, via the shared
// `ResultAttributeOption.audioTimeRange` / `Transcript.segments` shapes).
//
// An engine that can time words (Cohere Transcribe 2 with an asset that carries
// the alignment heads) conforms to `WordTimestampingEngine`. Timing is opt-in
// per call because it costs an extra head pass: `FullContextTranscriber` asks
// for it only when its `attributeOptions` contain `.audioTimeRange`, and every
// other path keeps calling the untimed `transcribe(audio:locale:)`.
//
// Long-form: `LongForm.transcribeTimed` cuts audio exactly as
// `LongForm.transcribe` does, times each chunk on its own and shifts its words
// by the chunk's start sample, so times are absolute on the input. Each chunk
// caps its word ends at its own last frame and the next chunk starts at or
// after that, so times are monotonic across seams (also enforced here).

import Foundation
import VoixfulEngine
import VoixfulSpeech

/// A full-context engine that can also time the words of a pass.
public protocol WordTimestampingEngine: FullContextEngine {
    /// Whether the loaded asset can time words (false: segments stay empty).
    nonisolated var supportsWordTimestamps: Bool { get }
    /// Like `transcribe(audio:locale:)`; with `wordTimestamps`, fills
    /// `Transcript.segments` with one segment per word (seconds from the start
    /// of `audio`). Runs under the engine's `SerialGate` like every entry point.
    func transcribe(audio: [Float], locale: Locale?, wordTimestamps: Bool) async throws -> Transcript
}

extension LongForm {

    /// `transcribe(audio:with:locale:)` with word segments: the same chunking
    /// and text join, each chunk timed (when the engine can) and its segments
    /// shifted by the chunk's start. An engine that cannot time words returns
    /// the joined text with no segments.
    public static func transcribeTimed<Engine: FullContextEngine>(
        audio: [Float], with engine: Engine, locale: Locale? = nil
    ) async throws -> Transcript {
        let timer = engine as? any WordTimestampingEngine
        let chunk = Int(Double(engine.maxAudioSamples) * fillFraction)
        var joined = ""
        var words: [Transcript.Segment] = []
        var lastEnd = 0.0
        for range in segments(audio, chunk: chunk) {
            let piece = Array(audio[range])
            let result: Transcript
            if let timer, timer.supportsWordTimestamps {
                result = try await timer.transcribe(audio: piece, locale: locale, wordTimestamps: true)
            } else {
                result = try await engine.transcribe(audio: piece, locale: locale)
            }
            joined = join(joined, result.text)
            let offset = Double(range.lowerBound) / 16_000
            let chunkEnd = Double(range.upperBound) / 16_000
            for s in result.segments {
                let start = min(max(offset + s.startTime, lastEnd), chunkEnd)
                let end = min(max(offset + s.endTime, start), chunkEnd)
                words.append(Transcript.Segment(text: s.text, startTime: start, endTime: end))
                lastEnd = end
            }
        }
        return Transcript(text: joined, segments: words, language: nil)
    }

    /// The transcript as an `AttributedString` whose word runs carry
    /// `\.voixful.audioTimeRange` (session time = `offset` + segment time).
    /// Segments are located in order in the text; text between them (spaces,
    /// untimed punctuation) carries no range. With no segments, the whole text
    /// carries `whole` (the utterance span), as the streaming backend does.
    public static func attributed(_ transcript: Transcript, offset: Double,
                                  whole: AudioTimeRange?) -> AttributedString {
        let text = transcript.text
        var out = AttributedString(text)
        guard !transcript.segments.isEmpty else {
            if let whole, !text.isEmpty { out.audioTimeRange = whole }
            return out
        }
        var cursor = text.startIndex
        for s in transcript.segments where !s.text.isEmpty {
            guard let r = text.range(of: s.text, range: cursor..<text.endIndex),
                  let ar = Range<AttributedString.Index>(r, in: out) else { continue }
            out[ar].audioTimeRange = AudioTimeRange(
                start: offset + s.startTime, duration: max(0, s.endTime - s.startTime))
            cursor = r.upperBound
        }
        return out
    }
}
