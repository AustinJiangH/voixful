// `voixful transcribe` timestamp output: the result text's
// `\.voixful.audioTimeRange` runs (per word for cohere2 with an alignment-head
// asset, one run per utterance for backends that only report the span) as
// word lines, JSON segments, or SRT / WebVTT cues.

import Foundation
import VoixfulSpeech

struct TimedRun: Encodable {
    let text: String
    let start: Double
    let end: Double
}

enum TimestampRendering {

    /// The timed runs of `text`, in order. Untimed characters between two
    /// timed runs (spaces, punctuation the aligner skips) stay out of `runs`
    /// but are kept by `cues` via `fullText` offsets.
    static func runs(_ text: AttributedString) -> [(run: TimedRun, range: Range<AttributedString.Index>)] {
        var out: [(TimedRun, Range<AttributedString.Index>)] = []
        for (value, range) in text.runs[AttributeScopes.VoixfulAttributes.AudioTimeRangeAttribute.self] {
            guard let value else { continue }
            let s = String(text[range].characters).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !s.isEmpty else { continue }
            out.append((TimedRun(text: s, start: value.start, end: value.start + value.duration), range))
        }
        return out
    }

    /// One line per timed run: `[00:01.230 --> 00:01.560] word`.
    static func lines(_ text: AttributedString) -> String {
        runs(text).map { "[\(clock($0.run.start, sep: ".")) --> \(clock($0.run.end, sep: "."))] \($0.run.text)" }
            .joined(separator: "\n")
    }

    struct Cue {
        let start: Double
        let end: Double
        let text: String
    }

    /// Group timed runs into subtitle cues: a new cue after sentence-final
    /// punctuation, after clause punctuation once the cue is half full, at a
    /// pause >= 1 s, or before it would pass `maxChars` (two 42-character
    /// lines) or `maxSeconds`. A cue's text
    /// runs from its first word up to the next cue's first word, so untimed
    /// punctuation between words is kept.
    static func cues(_ text: AttributedString, maxChars: Int = 84, maxSeconds: Double = 7) -> [Cue] {
        let timed = runs(text)
        guard !timed.isEmpty else { return [] }
        var groups: [[Int]] = [[]]
        for i in timed.indices {
            if let last = groups[groups.count - 1].last {
                let first = groups[groups.count - 1][0]
                let chars = String(text[timed[first].range.lowerBound..<timed[i].range.upperBound].characters).count
                let tail = String(text[timed[last].range.upperBound..<timed[i].range.lowerBound].characters)
                let lastChar = (timed[last].run.text + tail).trimmingCharacters(in: .whitespaces).last
                let sentenceEnd = lastChar.map { ".?!。？！…".contains($0) } ?? false
                let clauseEnd = lastChar.map { ",;:，、；：".contains($0) } ?? false
                let before = String(text[timed[first].range.lowerBound..<timed[last].range.upperBound].characters).count
                if sentenceEnd || (clauseEnd && before * 2 >= maxChars)
                    || timed[i].run.start - timed[last].run.end >= 1.0
                    || chars > maxChars || timed[i].run.end - timed[first].run.start > maxSeconds {
                    groups.append([])
                }
            }
            groups[groups.count - 1].append(i)
        }
        return groups.enumerated().map { g, idx in
            let lo = timed[idx[0]].range.lowerBound
            let hi = g + 1 < groups.count ? timed[groups[g + 1][0]].range.lowerBound : text.endIndex
            let s = String(text[lo..<hi].characters).trimmingCharacters(in: .whitespacesAndNewlines)
            return Cue(start: timed[idx[0]].run.start, end: timed[idx[idx.count - 1]].run.end, text: s)
        }
    }

    static func srt(_ text: AttributedString) -> String {
        cues(text).enumerated().map { i, c in
            "\(i + 1)\n\(clock(c.start, sep: ",", hours: true)) --> \(clock(c.end, sep: ",", hours: true))\n\(c.text)\n"
        }.joined(separator: "\n")
    }

    static func vtt(_ text: AttributedString) -> String {
        "WEBVTT\n\n" + cues(text).map { c in
            "\(clock(c.start, sep: ".", hours: true)) --> \(clock(c.end, sep: ".", hours: true))\n\(c.text)\n"
        }.joined(separator: "\n")
    }

    /// `[hh:]mm:ss<sep>mmm`.
    static func clock(_ t: Double, sep: String, hours: Bool = false) -> String {
        let ms = Int((max(0, t) * 1000).rounded())
        let h = ms / 3_600_000, m = ms / 60_000 % 60, s = ms / 1000 % 60, f = ms % 1000
        let tail = String(format: "%02d:%02d%@%03d", m, s, sep, f)
        return hours || h > 0 ? String(format: "%02d:", h) + tail : tail
    }
}
