// Real-asset regression for overlapping transcribe passes on ONE shared engine
// (the resident-model shape).
//
// Parakeet: a live transcriber with a 300 ms refresh stride is fed a whole
// one-sentence clip in one buffer and finalized immediately — `consume`
// launches a volatile refresh, `finalize` cancels it without awaiting and runs
// the final, so two `transcribe` calls hit the engine at once. Before the
// engine was gated, the two passes' prologues interleaved (final reset, refresh
// reset, final seed, refresh seed): the final decoded from a DOUBLY blank-seeded
// prediction state and came out lowercase / missing its head ("My name is
// Sarah…" → "my name is…" or "is Sarah…"); a cancelled refresh also kept
// running its full encode into the next utterance. Measured on v3 palette4,
// 8 `say` clips × 6 runs: 6/48 finals matched solo before, 48/48 after.
//
// Nemotron (batch `transcribe`): two overlapping calls — one cancelled, one
// not — must each match the solo transcript.
//
// Cohere Transcribe 2: overlapping calls with DIFFERENT locales on one engine
// (resident transcribers of different languages share it) — a cancelled
// refresh, an uncancelled concurrent pass and a final must each match the solo
// transcript for their own locale, and a live finalize() that abandons a
// refresh must match solo too.
//
// Gated on VOIXFUL_PARAKEET_MODEL / VOIXFUL_NEMOTRON_MODEL /
// VOIXFUL_COHERE2_MODEL (paths to the .aimodel); skipped otherwise. VOIXFUL_OVERLAP_CLIPS may name a directory of
// 16 kHz WAVs to use instead of fixtures/sample.wav; VOIXFUL_OVERLAP_RUNS sets
// runs per clip.

import AVFoundation
import XCTest
import VoixfulEngine
import VoixfulFullContext
import VoixfulParakeetTDT
import VoixfulCohereTranscribe2
@testable import VoixfulSpeech

final class OverlapIntegrationTests: XCTestCase {

    private func asset(_ env: String) throws -> URL {
        guard let path = ProcessInfo.processInfo.environment[env], !path.isEmpty else {
            throw XCTSkip("set \(env) to an .aimodel path to run")
        }
        let url = URL(fileURLWithPath: path)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("asset not present at \(url.path)")
        }
        return url
    }

    private var runs: Int { Int(ProcessInfo.processInfo.environment["VOIXFUL_OVERLAP_RUNS"] ?? "") ?? 6 }

    private func load(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                   frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buf)
        return try AudioInputConverter().convert(buf)
    }

    private func clips() throws -> [(String, [Float])] {
        if let dir = ProcessInfo.processInfo.environment["VOIXFUL_OVERLAP_CLIPS"], !dir.isEmpty {
            let names = try FileManager.default.contentsOfDirectory(atPath: dir)
                .filter { $0.hasSuffix(".wav") }.sorted()
            return try names.map { ($0, try load(URL(fileURLWithPath: dir).appendingPathComponent($0))) }
        }
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("fixtures/sample.wav")
        return [("sample.wav", try load(fixture))]
    }

    private func input(_ audio: [Float]) -> AnalyzerInput {
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                channels: 1, interleaved: false)!
        let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(audio.count))!
        buf.frameLength = AVAudioFrameCount(audio.count)
        audio.withUnsafeBufferPointer { src in
            buf.floatChannelData![0].update(from: src.baseAddress!, count: audio.count)
        }
        return AnalyzerInput(buffer: buf)
    }

    private func median(_ xs: [Double]) -> String {
        String(format: "%.1f", xs.sorted()[xs.count / 2])
    }

    private static func ms(since t0: CFAbsoluteTime) -> Double { (CFAbsoluteTimeGetCurrent() - t0) * 1000 }

    /// One buffer → finalize() immediately; returns the final text and how long
    /// `finalize()` took.
    private func liveFinal(_ engine: ParakeetTDTEngine, piecesURL: URL, audio: [Float])
        async throws -> (String, Double) {
        let live = LiveFullContextTranscriber<ParakeetTDTEngine>(
            engine: engine, piecesURL: piecesURL, refreshStrideMS: 300)
        try await live.prepare()
        let collector = Task { () throws -> String in
            var final = ""
            for try await r in live.results where r.isFinal { final = String(r.text.characters) }
            return final
        }
        try await live.consume(input(audio))
        let t0 = CFAbsoluteTimeGetCurrent()
        try await live.finalize()
        let finMS = Self.ms(since: t0)
        return (try await collector.value, finMS)
    }

    func testParakeetOverlappingRefreshAndFinalMatchSoloTranscript() async throws {
        let url = try asset("VOIXFUL_PARAKEET_MODEL")
        let pieces = url.appendingPathComponent("pieces.txt")
        let engine = try await ParakeetTDTEngine(modelURL: url, piecesURL: pieces)
        _ = try await engine.transcribe(audio: [Float](repeating: 0, count: 8_000))  // warm

        var total = 0, bad = 0
        var soloMS: [Double] = [], finMS: [Double] = []
        for (name, audio) in try clips() {
            var solo = ""
            for _ in 0..<5 {
                let t0 = CFAbsoluteTimeGetCurrent()
                solo = try await engine.transcribe(audio: audio).text
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                soloMS.append(Self.ms(since: t0))
            }
            for _ in 0..<runs {
                let (final, ms) = try await liveFinal(engine, piecesURL: pieces, audio: audio)
                finMS.append(ms)
                total += 1
                if final != solo {
                    bad += 1
                    print("[overlap] \(name) MISMATCH\n  solo:  \(solo)\n  final: \(final)")
                }
            }
        }
        print("[overlap] parakeet \(total - bad)/\(total) finals match solo; "
              + "solo pass median \(median(soloMS)) ms; finalize() median \(median(finMS)) ms")
        XCTAssertEqual(bad, 0, "\(bad)/\(total) overlapped finals differ from the solo transcript")
    }

    func testNemotronBatchOverlappingCallsMatchSoloTranscript() async throws {
        let url = try asset("VOIXFUL_NEMOTRON_MODEL")
        let engine = try await NemotronStreamingEngine(modelURL: url)
        _ = try await engine.transcribe(audio: [Float](repeating: 0, count: 8_000))  // warm

        var total = 0, bad = 0
        for (name, audio) in try clips() {
            let solo = try await engine.transcribe(audio: audio).text
                .trimmingCharacters(in: .whitespacesAndNewlines)
            for _ in 0..<runs {
                // A superseded refresh (cancelled once the final is issued) and
                // an uncancelled concurrent pass (NemotronStreamingTranscriber's
                // batch mode awaits its volatile pass inline, so finalize can
                // overlap it without cancelling it).
                let refresh = Task { try await engine.transcribe(audio: audio) }
                let concurrent = Task { try await engine.transcribe(audio: audio) }
                await Task.yield()
                let final = Task { try await engine.transcribe(audio: audio) }
                refresh.cancel()
                _ = try? await refresh.value
                for (label, t) in [("concurrent", concurrent), ("final", final)] {
                    let text = try await t.value.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    total += 1
                    if text != solo {
                        bad += 1
                        print("[overlap] nemotron \(name) \(label) MISMATCH\n  solo:  \(solo)\n  got:   \(text)")
                    }
                }
            }
        }
        print("[overlap] nemotron \(total - bad)/\(total) overlapped passes match solo")
        XCTAssertEqual(bad, 0, "\(bad)/\(total) overlapped Nemotron passes differ from solo")
    }

    func testCohere2OverlappingLocalesMatchSoloTranscripts() async throws {
        let url = try asset("VOIXFUL_COHERE2_MODEL")
        let engine = try await Cohere2Engine(modelURL: url, piecesURL: url)
        // warm (silence returns before the encoder; the warm-up noise does not)
        _ = try await engine.transcribe(audio: Cohere2Engine.warmUpAudio)
        let locales = [Locale(identifier: "en-US"), Locale(identifier: "auto"), Locale(identifier: "de-DE")]

        var total = 0, bad = 0
        for (name, audio) in try clips() {
            var solo: [String: String] = [:]
            for loc in locales {
                solo[loc.identifier] = try await engine.transcribe(audio: audio, locale: loc).text
            }
            for run in 0..<runs {
                let a = locales[run % locales.count], b = locales[(run + 1) % locales.count]
                let refresh = Task { try await engine.transcribe(audio: audio, locale: b) }
                let concurrent = Task { try await engine.transcribe(audio: audio, locale: b) }
                await Task.yield()
                let final = Task { try await engine.transcribe(audio: audio, locale: a) }
                refresh.cancel()
                _ = try? await refresh.value
                for (label, loc, t) in [("concurrent", b, concurrent), ("final", a, final)] {
                    let text = try await t.value.text
                    total += 1
                    if text != solo[loc.identifier] {
                        bad += 1
                        print("[overlap] cohere2 \(name) \(label) [\(loc.identifier)] MISMATCH\n"
                              + "  solo:  \(solo[loc.identifier] ?? "")\n  got:   \(text)")
                    }
                }
                // Live path: one buffer, finalize() immediately (abandons the refresh).
                let live = LiveFullContextTranscriber<Cohere2Engine>(
                    engine: engine, piecesURL: url, locale: a, refreshStrideMS: 300)
                try await live.prepare()
                let collector = Task { () throws -> String in
                    var out = ""
                    for try await r in live.results where r.isFinal { out = String(r.text.characters) }
                    return out
                }
                try await live.consume(input(audio))
                try await live.finalize()
                let liveFinal = try await collector.value
                total += 1
                if liveFinal != solo[a.identifier] {
                    bad += 1
                    print("[overlap] cohere2 \(name) live final [\(a.identifier)] MISMATCH\n"
                          + "  solo:  \(solo[a.identifier] ?? "")\n  got:   \(liveFinal)")
                }
            }
        }
        print("[overlap] cohere2 \(total - bad)/\(total) overlapped passes match solo")
        XCTAssertEqual(bad, 0, "\(bad)/\(total) overlapped Cohere 2 passes differ from solo")
    }
}

// Live path with language auto-detection on a mixed-language clip: paced
// buffers (5x real time) through LiveFullContextTranscriber, printing every
// partial — what a live user sees while the utterance grows, including the
// short early refreshes and the head commits (each committed head and the tail
// detect their language independently). Gated on VOIXFUL_COHERE2_MODEL and
// VOIXFUL_COHERE2_LIVE_CLIP (a 16 kHz WAV). Always asserts that partials were
// emitted, the final is non-empty, and the final keeps at least
// VOIXFUL_COHERE2_LIVE_MIN_RECALL (default 0.5) of the batch auto-detect
// transcript's tokens (words; Han/kana characters count one each) — live may
// lose a sentence at a language switch the batch pass kept, but not most of
// the clip. VOIXFUL_COHERE2_LIVE_EXPECT may additionally list `|`-separated
// substrings the final transcript must contain.
final class Cohere2LiveAutoTests: XCTestCase {
    func testLiveAutoDetectOnMixedClip() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["VOIXFUL_COHERE2_MODEL"], let clip = env["VOIXFUL_COHERE2_LIVE_CLIP"] else {
            throw XCTSkip("set VOIXFUL_COHERE2_MODEL and VOIXFUL_COHERE2_LIVE_CLIP")
        }
        let url = URL(fileURLWithPath: model)
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: clip))
        let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buf)
        let audio = try AudioInputConverter().convert(buf)

        // Batch auto-detect reference on the same engine.
        let engine = try await Cohere2Engine(modelURL: url, piecesURL: url)
        let batch = try await LongForm.transcribe(audio: audio, with: engine, locale: .autoDetect)
        Self.log("[live-auto] batch: \(batch)")

        let live = LiveFullContextTranscriber<Cohere2Engine>(
            engine: engine, piecesURL: url, locale: .autoDetect, refreshStrideMS: 700)
        try await live.prepare()
        let t0 = CFAbsoluteTimeGetCurrent()
        let collector = Task { () throws -> (final: String, partials: Int) in
            var final = "", partials = 0
            for try await r in live.results {
                let text = String(r.text.characters)
                if r.isFinal { final = text } else if !text.isEmpty { partials += 1 }
                Self.log(String(format: "[live-auto] t=%5.1fs %@ %@", CFAbsoluteTimeGetCurrent() - t0,
                             r.isFinal ? "FINAL" : "part ", text))
            }
            return (final, partials)
        }
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
        let step = 8_000   // 0.5 s buffers, fed every 0.1 s
        var i = 0
        while i < audio.count {
            let n = min(step, audio.count - i)
            let b = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(n))!
            b.frameLength = AVAudioFrameCount(n)
            audio.withUnsafeBufferPointer { src in
                b.floatChannelData![0].update(from: src.baseAddress!.advanced(by: i), count: n)
            }
            try await live.consume(AnalyzerInput(buffer: b))
            try await Task.sleep(nanoseconds: 100_000_000)
            i += n
        }
        try await live.finalize()
        let (final, partials) = try await collector.value

        XCTAssertGreaterThan(partials, 0, "no volatile partials while the clip streamed")
        XCTAssertFalse(batch.isEmpty, "batch auto-detect transcript is empty")
        XCTAssertFalse(final.isEmpty, "live final transcript is empty")
        let minRecall = Double(env["VOIXFUL_COHERE2_LIVE_MIN_RECALL"] ?? "") ?? 0.5
        let recall = Self.tokenRecall(reference: batch, hypothesis: final)
        Self.log(String(format: "[live-auto] live final keeps %.0f%% of the batch tokens", recall * 100))
        XCTAssertGreaterThanOrEqual(recall, minRecall, "live final lost most of the batch transcript:\n"
                                    + "  batch: \(batch)\n  live:  \(final)")
        for expect in (env["VOIXFUL_COHERE2_LIVE_EXPECT"] ?? "").split(separator: "|") where !expect.isEmpty {
            XCTAssertTrue(final.contains(expect), "final transcript lacks '\(expect)': \(final)")
        }
    }

    /// stderr, unbuffered: stdout `print` from a long test can be lost when
    /// the output is piped.
    static func log(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    /// Lowercased words with punctuation stripped; Han / kana characters are
    /// one token each (no spaces in zh / ja).
    static func tokens(_ text: String) -> [String] {
        var out: [String] = [], word = ""
        func flush() { if !word.isEmpty { out.append(word); word = "" } }
        for ch in text.lowercased() {
            let v = ch.unicodeScalars.first!.value
            let cjk = (0x3040...0x30FF).contains(v) || (0x3400...0x4DBF).contains(v) || (0x4E00...0x9FFF).contains(v)
            if cjk { flush(); out.append(String(ch)) }
            else if ch.isLetter || ch.isNumber { word.append(ch) }
            else { flush() }
        }
        flush()
        return out
    }

    /// Fraction of `reference`'s tokens (as a multiset) found in `hypothesis`.
    static func tokenRecall(reference: String, hypothesis: String) -> Double {
        let ref = tokens(reference)
        guard !ref.isEmpty else { return 1 }
        var have: [String: Int] = [:]
        for t in tokens(hypothesis) { have[t, default: 0] += 1 }
        var hit = 0
        for t in ref where (have[t] ?? 0) > 0 { have[t]! -= 1; hit += 1 }
        return Double(hit) / Double(ref.count)
    }
}
