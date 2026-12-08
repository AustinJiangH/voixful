// Cohere Transcribe 2 word-timestamp host logic — no asset needed.
//
// Exactness against upstream comes from `fixtures/cohere2-timestamps/
// aligner-vectors.json`, written by `python -m cohere2_convert.alignment
// vectors`: torchaudio `forced_align` + `merge_tokens` on random (and tied)
// log-probs, upstream `_place_word_boundaries` on random scores, and the
// alignment tokenizer's labels for tricky words. The tokenizer tests also need
// upstream's `alignment_tokenizer/tokenizer.json` (HF cache, or a `-ts` asset
// under VOIXFUL_TEST_MODELS_DIR) and skip without it.

import Foundation
import XCTest
@testable import VoixfulEngine
import VoixfulFullContext
import VoixfulSpeech

enum Cohere2TimestampFixtures {
    static let root = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    static let dir = root.appendingPathComponent("fixtures/cohere2-timestamps")

    static func json(_ name: String) throws -> [String: Any] {
        let url = dir.appendingPathComponent(name)
        guard let data = try? Data(contentsOf: url),
              let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw XCTSkip("fixture missing: \(url.path)") }
        return obj
    }

    /// Upstream's alignment tokenizer: a `-ts` asset's sidecar, else the HF cache.
    static func alignmentTokenizerURL() -> URL? {
        let fm = FileManager.default
        if let d = ProcessInfo.processInfo.environment["VOIXFUL_TEST_MODELS_DIR"] {
            for a in ["cohere-transcribe-2.0-nano-palette8-ts.aimodel", "cohere-transcribe-2.0-palette8-ts.aimodel"] {
                let u = URL(fileURLWithPath: d).appendingPathComponent(a).appendingPathComponent("alignment_tokenizer.json")
                if fm.fileExists(atPath: u.path) { return u }
            }
        }
        for repo in ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"] {
            let snaps = URL(fileURLWithPath: NSHomeDirectory())
                .appendingPathComponent(".cache/huggingface/hub/models--CohereLabs--\(repo)/snapshots")
            for s in (try? fm.contentsOfDirectory(atPath: snaps.path)) ?? [] {
                let u = snaps.appendingPathComponent(s).appendingPathComponent("alignment_tokenizer/tokenizer.json")
                if fm.fileExists(atPath: u.path) { return u }
            }
        }
        return nil
    }

    static func tokenizer() throws -> Cohere2AlignmentTokenizer {
        guard let url = alignmentTokenizerURL() else {
            throw XCTSkip("upstream alignment tokenizer not found (HF cache or a -ts asset)")
        }
        return try Cohere2AlignmentTokenizer(url: url)
    }
}

final class Cohere2AlignmentTests: XCTestCase {

    // MARK: - CTC forced alignment == torchaudio

    func testForcedAlignMatchesTorchaudio() throws {
        let doc = try Cohere2TimestampFixtures.json("aligner-vectors.json")
        let cases = try XCTUnwrap(doc["ctc"] as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(cases.count, 30)
        for (n, c) in cases.enumerated() {
            let T = c["T"] as! Int, C = c["C"] as! Int
            let targets = c["targets"] as! [Int]
            let lp = (c["log_probs"] as! [Double]).map(Float.init)
            let expected = (c["spans"] as! [[Int]]).map { ($0[0], $0[1]) }
            let got = try XCTUnwrap(Cohere2Aligner.forcedAlignSpans(
                logProbs: lp, T: T, C: C, targets: targets, blank: C - 1), "case \(n)")
            XCTAssertEqual(got.map(\.0), expected.map(\.0), "case \(n) starts")
            XCTAssertEqual(got.map(\.1), expected.map(\.1), "case \(n) ends")
        }
    }

    func testForcedAlignNeedsAFramePerLabelAndRepeat() {
        // "a a" needs a blank between: 3 frames; 2 are too few
        let lp = [Float](repeating: -1, count: 2 * 2)
        XCTAssertNil(Cohere2Aligner.forcedAlignSpans(logProbs: lp, T: 2, C: 2, targets: [0, 0], blank: 1))
        let lp3 = [Float](repeating: -1, count: 3 * 2)
        let s = Cohere2Aligner.forcedAlignSpans(logProbs: lp3, T: 3, C: 2, targets: [0, 0], blank: 1)
        XCTAssertEqual(s?.map(\.0), [0, 2])
        XCTAssertEqual(s?.map(\.1), [1, 3])
    }

    // MARK: - Boundary DP == upstream

    func testBoundaryPlacementMatchesUpstream() throws {
        let doc = try Cohere2TimestampFixtures.json("aligner-vectors.json")
        let cases = try XCTUnwrap(doc["dp"] as? [[String: Any]])
        var feasible = 0
        for (n, c) in cases.enumerated() {
            let anchors = (c["anchors"] as! [[Double]]).map { ($0[0], $0[1]) }
            let got = Cohere2Aligner.placeWordBoundaries(
                startScores: c["start_scores"] as! [Double], endScores: c["end_scores"] as! [Double],
                anchors: anchors, window: c["window"] as! Double, penalty: c["penalty"] as! Double,
                minDuration: c["min_duration"] as! Int)
            if let expected = c["result"] as? [[Int]] {
                feasible += 1
                let g = try XCTUnwrap(got, "case \(n): expected a placement")
                XCTAssertEqual(g.map { [$0.0, $0.1] }, expected, "case \(n)")
            } else {
                XCTAssertNil(got, "case \(n): expected infeasible")
            }
        }
        XCTAssertGreaterThan(feasible, 10)
    }

    // MARK: - Alignment tokenizer == upstream

    func testTokenizerMatchesUpstreamOnTrickyWords() throws {
        let tok = try Cohere2TimestampFixtures.tokenizer()
        let doc = try Cohere2TimestampFixtures.json("aligner-vectors.json")
        for c in try XCTUnwrap(doc["tokenizer"] as? [[String: Any]]) {
            for w in c["words"] as! [[String: Any]] {
                let text = w["text"] as! String
                let expected = (w["labels"] as! [Int]).map(Int32.init)
                XCTAssertEqual(tok.labels(Cohere2Aligner.foldForLabels(text)), expected, "\(text.debugDescription)")
            }
        }
    }

    func testTokenizerMatchesUpstreamOnEveryFixtureWord() throws {
        let tok = try Cohere2TimestampFixtures.tokenizer()
        var checked = 0, mismatches: [String] = []
        for file in ["cohere2-nano-word-times.json", "cohere2-2.0-word-times.json"] {
            let doc = try Cohere2TimestampFixtures.json(file)
            for clip in doc["clips"] as! [[String: Any]] {
                for w in clip["labels"] as! [[String: Any]] {
                    let text = w["text"] as! String
                    let expected = (w["labels"] as! [Int]).map(Int32.init)
                    if tok.labels(Cohere2Aligner.foldForLabels(text)) != expected { mismatches.append(text) }
                    checked += 1
                }
            }
        }
        XCTAssertGreaterThan(checked, 2000)
        XCTAssertEqual(mismatches, [], "\(mismatches.count)/\(checked) words differ")
    }

    // MARK: - Aligner on synthetic logits

    /// A 3-class head (a, b, blank) with each label peaking on chosen frames.
    private func syntheticAligner() -> Cohere2Aligner {
        // The tokenizer is unused by `align`; any real one would do — build a stub file.
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("c2-stub-\(UUID()).json")
        let json = #"{"model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"b":2,"▁":3},"merges":[]}}"#
        try! json.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        let tok = try! Cohere2AlignmentTokenizer(url: url)
        return Cohere2Aligner(config: .init(blankId: 3, vocabSize: 4), tokenizer: tok)
    }

    private func peaks(_ frames: Int, _ at: [Int: Int32]) -> (Int, Int32) -> Float {
        { t, c in
            if let l = at[t] { return c == l ? -0.01 : -8 }
            return c == 3 ? -0.01 : -8
        }
    }

    func testCTCTimesWithoutBoundaryHead() {
        let al = syntheticAligner()
        let words = [Cohere2Aligner.Word(text: "A", labels: [1]),
                     Cohere2Aligner.Word(text: ",", labels: []),         // untimed punctuation
                     Cohere2Aligner.Word(text: "B", labels: [2, 1])]
        // a at frame 2, b at 5-6, a at 9 (encoder frames, 80 ms)
        let out = al.align(words: words, frames: 12, melFrames: 92,
                           logProb: peaks(12, [2: 1, 5: 2, 6: 2, 9: 1]), boundary: nil)
        XCTAssertEqual(out.map(\.text), ["A", "B"])
        XCTAssertEqual(out[0].start, 0.16, accuracy: 1e-9)
        XCTAssertEqual(out[0].end, 0.24, accuracy: 1e-9)
        XCTAssertEqual(out[1].start, 0.40, accuracy: 1e-9)
        XCTAssertEqual(out[1].end, 0.80, accuracy: 1e-9)
    }

    func testEndIsCappedAtTheValidFrames() {
        let al = syntheticAligner()
        let out = al.align(words: [.init(text: "A", labels: [1])], frames: 4, melFrames: 27,
                           logProb: peaks(4, [3: 1]), boundary: nil)
        XCTAssertEqual(out.first?.end ?? 0, 0.27, accuracy: 1e-9)   // frame 3 ends at 32 -> capped at 27
    }

    func testFramesSplitInTwoForFastSpeech() {
        let al = syntheticAligner()
        // 3 labels + 0 repeats on 2 frames: needs the split (4 half-frames of 40 ms)
        let words = [Cohere2Aligner.Word(text: "AB", labels: [1, 2]), .init(text: "A", labels: [1])]
        let out = al.align(words: words, frames: 2, melFrames: 16,
                           logProb: { _, c in c == 3 ? -5 : -1 }, boundary: nil)
        XCTAssertEqual(out.count, 2)
        // half-frames are 4 spectrogram frames (40 ms): every time lands on that grid
        for w in out {
            XCTAssertEqual((w.start / 0.04).rounded() * 0.04, w.start, accuracy: 1e-9)
        }
        XCTAssertLessThanOrEqual(out[0].end, out[1].start + 1e-9)
        // and an impossible case (5 labels on 2 frames) is left unaligned
        let none = al.align(words: [.init(text: "x", labels: [1, 2, 1, 2, 1])], frames: 2, melFrames: 16,
                            logProb: { _, _ in -1 }, boundary: nil)
        XCTAssertEqual(none, [])
    }

    func testBoundaryHeadRefinesTo10ms() {
        let al = syntheticAligner()
        let words = [Cohere2Aligner.Word(text: "A", labels: [1]), .init(text: "B", labels: [2])]
        let mel = 100
        var b = [Float](repeating: -6, count: mel * 2)
        b[13 * 2] = 6        // A starts at 0.13
        b[29 * 2 + 1] = 6    // A ends at 0.29
        b[41 * 2] = 6        // B starts at 0.41
        b[67 * 2 + 1] = 6    // B ends at 0.67
        let out = al.align(words: words, frames: 13, melFrames: mel,
                           logProb: peaks(13, [2: 1, 6: 2]), boundary: b)
        XCTAssertEqual(out.map(\.start), [0.13, 0.41].map { $0 }, accuracy: 1e-9)
        XCTAssertEqual(out.map(\.end), [0.29, 0.67], accuracy: 1e-9)
    }

    func testWordSplittingSpacedVersusCJK() throws {
        let al = syntheticAligner()
        XCTAssertEqual(al.words(text: "Hello,  world.", pieces: [], language: "en").map(\.text), ["Hello,", "world."])
        XCTAssertEqual(al.words(text: "你好。", pieces: [" 你", "好", "。"], language: "zh").map(\.text), ["你", "好", "。"])
        // auto-detect: majority Han/kana letters -> per token
        XCTAssertTrue(al.isNoSpace(text: "二十九岁的Mala医生", language: nil))
        XCTAssertFalse(al.isNoSpace(text: "The 東京 office", language: nil))
        XCTAssertFalse(al.isNoSpace(text: "東京", language: "en"))
    }

    // MARK: - Long-form offsets + attributed runs

    func testLongFormTimedOffsetsAndMonotonicSeams() async throws {
        let engine = try await TimedMock(modelURL: URL(fileURLWithPath: "/dev/null"), piecesURL: URL(fileURLWithPath: "/dev/null"))
        // 3.5 s of "speech" (no silence: cuts fall at the window limits)
        let audio = [Float](repeating: 0.1, count: 56_000)
        let t = try await LongForm.transcribeTimed(audio: audio, with: engine)
        let ranges = LongForm.segments(audio, chunk: Int(Double(engine.maxAudioSamples) * LongForm.fillFraction))
        XCTAssertGreaterThan(ranges.count, 2)
        XCTAssertEqual(t.segments.count, ranges.count * 2)
        for (k, r) in ranges.enumerated() {
            let off = Double(r.lowerBound) / 16_000
            XCTAssertEqual(t.segments[2 * k].startTime, off + 0.1, accuracy: 1e-9)
            XCTAssertLessThanOrEqual(t.segments[2 * k + 1].endTime, Double(r.upperBound) / 16_000 + 1e-9)
        }
        for (a, b) in zip(t.segments, t.segments.dropFirst()) {
            XCTAssertLessThanOrEqual(a.startTime, a.endTime)
            XCTAssertLessThanOrEqual(a.endTime, b.startTime + 1e-9)
        }
        XCTAssertEqual(t.text, Array(repeating: "one two", count: ranges.count).joined(separator: " "))
        // untimed path: same text, no segments, nothing timed by the mock
        let plain = try await LongForm.transcribe(audio: audio, with: engine)
        XCTAssertEqual(plain, t.text)
    }

    func testAttributedRunsCarryWordTimes() {
        let t = Transcript(text: "Hello, big world.", segments: [
            .init(text: "Hello,", startTime: 0.5, endTime: 0.9),
            .init(text: "world.", startTime: 1.2, endTime: 1.6),
        ], language: nil)
        let a = LongForm.attributed(t, offset: 10, whole: nil)
        var timed: [(String, AudioTimeRange)] = []
        for (v, r) in a.runs[AttributeScopes.VoixfulAttributes.AudioTimeRangeAttribute.self] {
            if let v { timed.append((String(a[r].characters), v)) }
        }
        XCTAssertEqual(timed.map(\.0), ["Hello,", "world."])
        XCTAssertEqual(timed[0].1.start, 10.5, accuracy: 1e-9)
        XCTAssertEqual(timed[1].1.duration, 0.4, accuracy: 1e-9)
        XCTAssertEqual(String(a.characters), t.text)
        // no segments -> one run over the whole utterance
        let w = LongForm.attributed(Transcript(text: "x y", segments: [], language: nil), offset: 0,
                                    whole: AudioTimeRange(start: 1, duration: 2))
        XCTAssertEqual(w.runs.count, 1)
        XCTAssertEqual(w.audioTimeRange, AudioTimeRange(start: 1, duration: 2))
    }
}

/// 1 s window; each pass returns "one two" timed at 0.1-0.3 and 0.4 s-to-the-end
/// (deliberately past the chunk end, which the long-form path must cap).
private actor TimedMock: WordTimestampingEngine {
    static let displayName = "TimedMock"
    static let identifierSuffix = "timedmock"
    static var supportedLocales: [Locale] { [Locale(identifier: "en-US")] }
    nonisolated let maxAudioSamples = 16_000
    nonisolated let supportsWordTimestamps = true
    init(modelURL: URL, piecesURL: URL) async throws {}
    func prewarm() {}
    func transcribe(audio: [Float]) async throws -> Transcript {
        Transcript(text: "one two", segments: [], language: nil)
    }
    func transcribe(audio: [Float], locale: Locale?, wordTimestamps: Bool) async throws -> Transcript {
        let d = Double(audio.count) / 16_000
        return Transcript(text: "one two", segments: wordTimestamps ? [
            .init(text: "one", startTime: 0.1, endTime: 0.3),
            .init(text: "two", startTime: 0.4, endTime: d + 0.5),
        ] : [], language: nil)
    }
}

private func XCTAssertEqual(_ a: [Double], _ b: [Double], accuracy: Double,
                            file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(a.count, b.count, file: file, line: line)
    for (x, y) in zip(a, b) { XCTAssertEqual(x, y, accuracy: accuracy, file: file, line: line) }
}
