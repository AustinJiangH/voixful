// Cohere Transcribe 2 word timestamps on device vs upstream (transformers, fp32)
// — `fixtures/cohere2-timestamps/cohere2-<size>-word-times.json`, written by
// `python -m cohere2_convert.alignment reference --model <size>`.
//
// Gated like BackendIntegrationTests: VOIXFUL_TEST_MODELS_DIR must hold the
// `-v2` assets (converted with `--alignment-heads`; VOIXFUL_COHERE2_TS_ASSETS
// = "<nano>,<2.0>" names others, e.g. the older `-ts` builds), and the FLEURS clips come
// from the upstream repos' `tests/audio` in the HF cache. Words are matched in
// order by text (an LCS), so a word the port transcribes differently is
// skipped rather than shifting every later comparison. Prints the error
// distribution per language; asserts the overall median is within 40 ms.

import AVFoundation
import Foundation
import XCTest
@testable import VoixfulEngine
import VoixfulFullContext

final class Cohere2TimestampFixtureTests: XCTestCase {

    static let assets: [(String, String)] = {
        let names = ProcessInfo.processInfo.environment["VOIXFUL_COHERE2_TS_ASSETS"]?
            .split(separator: ",").map(String.init) ?? []
        return [
            (names.count == 2 ? names[0] : "cohere-transcribe-2.0-nano-v2.aimodel", "cohere2-nano-word-times.json"),
            (names.count == 2 ? names[1] : "cohere-transcribe-2.0-v2.aimodel", "cohere2-2.0-word-times.json"),
        ]
    }()
    static let textOnlyAsset = "cohere-transcribe-2.0-nano-palette8.aimodel"

    private func modelsDir() throws -> URL {
        guard let d = ProcessInfo.processInfo.environment["VOIXFUL_TEST_MODELS_DIR"], !d.isEmpty else {
            throw XCTSkip("set VOIXFUL_TEST_MODELS_DIR to run the Cohere 2 timestamp fixture tests")
        }
        return URL(fileURLWithPath: d)
    }

    // MARK: - Audio from a fixture recipe

    static func upstreamAudioDir() -> URL? {
        let snaps = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots")
        for s in (try? FileManager.default.contentsOfDirectory(atPath: snaps.path)) ?? [] {
            let d = snaps.appendingPathComponent(s).appendingPathComponent("tests/audio")
            if FileManager.default.fileExists(atPath: d.path) { return d }
        }
        return nil
    }

    static func readWav(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let fmt = file.processingFormat
        guard fmt.sampleRate == 16_000,
              let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(file.length))
        else { throw XCTSkip("\(url.lastPathComponent): expected 16 kHz") }
        try file.read(into: buf)
        let n = Int(buf.frameLength), ch = Int(fmt.channelCount)
        var out = [Float](repeating: 0, count: n)
        for c in 0..<ch {
            let p = buf.floatChannelData![c]
            for i in 0..<n { out[i] += p[i] / Float(ch) }
        }
        return out
    }

    /// The clip's files joined with `gap_samples` zeros, exactly as alignment.py builds it.
    static func clipAudio(_ clip: [String: Any]) throws -> [Float] {
        let gap = clip["gap_samples"] as? Int ?? 0
        var audio: [Float] = []
        for (i, f) in (clip["files"] as! [String]).enumerated() {
            let url: URL
            if f.hasPrefix("hf:") {
                guard let d = upstreamAudioDir() else { throw XCTSkip("upstream test clips not in the HF cache") }
                url = d.appendingPathComponent(String(f.dropFirst(3)))
            } else {
                url = Cohere2TimestampFixtures.root.appendingPathComponent(f)
            }
            guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("missing clip \(url.path)") }
            if i > 0 { audio += [Float](repeating: 0, count: gap) }
            audio += try readWav(url)
        }
        return audio
    }

    // MARK: - Matching

    static func norm(_ s: String) -> String { s.precomposedStringWithCompatibilityMapping }

    /// |start| and |end| errors (s) of `got` vs `ref`, words matched in order by text (LCS).
    static func errors(ref: [(String, Double, Double)], got: [(String, Double, Double)]) -> (errs: [Double], matched: Int) {
        let a = ref.map { norm($0.0) }, b = got.map { norm($0.0) }
        let n = a.count, m = b.count
        var dp = [[Int]](repeating: [Int](repeating: 0, count: m + 1), count: n + 1)
        if n > 0, m > 0 {
            for i in stride(from: n - 1, through: 0, by: -1) {
                for j in stride(from: m - 1, through: 0, by: -1) {
                    dp[i][j] = a[i] == b[j] ? dp[i + 1][j + 1] + 1 : max(dp[i + 1][j], dp[i][j + 1])
                }
            }
        }
        var i = 0, j = 0, errs: [Double] = [], matched = 0
        while i < n, j < m {
            if a[i] == b[j] {
                errs += [abs(ref[i].1 - got[j].1), abs(ref[i].2 - got[j].2)]
                matched += 1; i += 1; j += 1
            } else if dp[i + 1][j] >= dp[i][j + 1] { i += 1 } else { j += 1 }
        }
        return (errs, matched)
    }

    static func summary(_ e: [Double]) -> String {
        guard !e.isEmpty else { return "n=0" }
        let s = e.sorted()
        func q(_ p: Double) -> Double { s[min(s.count - 1, Int((Double(s.count - 1) * p).rounded()))] * 1000 }
        let within40 = Double(s.filter { $0 <= 0.0405 }.count) / Double(s.count) * 100
        return String(format: "n=%d median=%.0fms p90=%.0fms p95=%.0fms max=%.0fms <=40ms=%.0f%%",
                      s.count, q(0.5), q(0.9), q(0.95), (s.last ?? 0) * 1000, within40)
    }

    // MARK: - Tests

    func testWordTimesMatchUpstream() async throws {
        let dir = try modelsDir()
        var ran = 0
        for (asset, fixture) in Self.assets {
            let url = dir.appendingPathComponent(asset)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let doc = try Cohere2TimestampFixtures.json(fixture)
            let engine = try await Cohere2Engine(modelURL: url, piecesURL: url)
            XCTAssertTrue(engine.supportsWordTimestamps, asset)
            var byLang: [String: [Double]] = [:]
            var all: [Double] = []
            var report: [String] = []
            for clip in doc["clips"] as! [[String: Any]] {
                let name = clip["name"] as! String
                let lang = clip["language"] as! String
                let audio = try Self.clipAudio(clip)
                XCTAssertEqual(audio.count, clip["samples"] as! Int, name)
                let t = try await LongForm.transcribeTimed(
                    audio: audio, with: engine, locale: Locale(identifier: lang))
                let ref = (clip["words"] as! [[String: Any]]).map {
                    ($0["text"] as! String, $0["start"] as! Double, $0["end"] as! Double)
                }
                let got = t.segments.map { ($0.text, $0.startTime, $0.endTime) }
                // monotonic, inside the audio
                let dur = Double(audio.count) / 16_000
                for (a, b) in zip(got, got.dropFirst()) {
                    XCTAssertLessThanOrEqual(a.2, b.1 + 1e-9, "\(name): \(a.0) ends after \(b.0) starts")
                }
                for g in got {
                    XCTAssertLessThanOrEqual(g.1, g.2, "\(name): \(g.0)")
                    XCTAssertGreaterThanOrEqual(g.1, 0, name)
                    XCTAssertLessThanOrEqual(g.2, dur + 1e-9, name)
                }
                let (errs, matched) = Self.errors(ref: ref, got: got)
                XCTAssertGreaterThanOrEqual(Double(matched), 0.8 * Double(ref.count),
                                            "\(name): only \(matched)/\(ref.count) words match upstream")
                byLang[lang, default: []] += errs
                all += errs
                report.append("  \(name) [\(lang)] \(matched)/\(ref.count) words: \(Self.summary(errs))")
            }
            print("[cohere2 timestamps] \(asset) vs upstream fp32:")
            report.forEach { print($0) }
            for (lang, e) in byLang.sorted(by: { $0.key < $1.key }) { print("  \(lang): \(Self.summary(e))") }
            print("  ALL: \(Self.summary(all))")
            let median = all.sorted()[all.count / 2]
            XCTAssertLessThanOrEqual(median, 0.04, "\(asset): median word-time error")
            ran += 1
        }
        if ran == 0 { throw XCTSkip("no Cohere Transcribe 2 -ts asset present") }
    }

    /// The published assets have no alignment heads: they keep working,
    /// text only, with empty segments even when timestamps are asked for.
    func testTextOnlyAssetGivesNoSegments() async throws {
        let url = try modelsDir().appendingPathComponent(Self.textOnlyAsset)
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("asset not present: \(Self.textOnlyAsset)") }
        let engine = try await Cohere2Engine(modelURL: url, piecesURL: url)
        XCTAssertFalse(engine.supportsWordTimestamps)
        let audio = try Self.readWav(Cohere2TimestampFixtures.root.appendingPathComponent("fixtures/sample.wav"))
        let t = try await engine.transcribe(audio: audio, locale: Locale(identifier: "en-US"), wordTimestamps: true)
        XCTAssertTrue(t.text.hasPrefix("The quick brown fox"), t.text)
        XCTAssertEqual(t.segments.count, 0)
        let lf = try await LongForm.transcribeTimed(audio: audio, with: engine, locale: Locale(identifier: "en-US"))
        XCTAssertEqual(lf.text, t.text)
        XCTAssertEqual(lf.segments.count, 0)
    }

    /// Timestamps are opt-in: the same engine without the flag returns the same
    /// text and no segments.
    func testTimestampsAreOptIn() async throws {
        let dir = try modelsDir()
        let url = dir.appendingPathComponent(Self.assets[0].0)
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("asset not present: \(Self.assets[0].0)") }
        let engine = try await Cohere2Engine(modelURL: url, piecesURL: url)
        let audio = try Self.readWav(Cohere2TimestampFixtures.root.appendingPathComponent("fixtures/sample.wav"))
        let en = Locale(identifier: "en-US")
        let plain = try await engine.transcribe(audio: audio, locale: en)
        let timed = try await engine.transcribe(audio: audio, locale: en, wordTimestamps: true)
        XCTAssertEqual(plain.segments.count, 0)
        XCTAssertEqual(plain.text, timed.text)
        XCTAssertEqual(timed.segments.map(\.text), timed.text.split(separator: " ").map(String.init))
    }
    /// Opt-in benchmark (VOIXFUL_COHERE2_BENCH=1; noisy on a shared machine):
    /// warm passes of the published (text-only) asset, the timestamp asset without
    /// timestamps and with them, interleaved round-robin; best and median.
    func testBenchmarkTimestampCost() async throws {
        guard ProcessInfo.processInfo.environment["VOIXFUL_COHERE2_BENCH"] == "1" else {
            throw XCTSkip("set VOIXFUL_COHERE2_BENCH=1 to run")
        }
        let dir = try modelsDir()
        let rounds = Int(ProcessInfo.processInfo.environment["VOIXFUL_COHERE2_BENCH_ROUNDS"] ?? "") ?? 15
        let pairs = [(Self.textOnlyAsset, Self.assets[0].0),
                     ("cohere-transcribe-2.0-palette8.aimodel", Self.assets[1].0)]
        let clips: [(String, [Float], Locale)] = [
            ("sample 5.5s", try Self.readWav(Cohere2TimestampFixtures.root.appendingPathComponent("fixtures/sample.wav")),
             Locale(identifier: "en-US")),
            ("en 25.7s", try Self.clipAudio(["files": ["hf:en_us-1852__row_000300.wav"]]), Locale(identifier: "en-US")),
        ]
        for (plainName, tsName) in pairs {
            let pu = dir.appendingPathComponent(plainName), tu = dir.appendingPathComponent(tsName)
            guard FileManager.default.fileExists(atPath: pu.path), FileManager.default.fileExists(atPath: tu.path) else { continue }
            let plain = try await Cohere2Engine(modelURL: pu, piecesURL: pu)
            let ts = try await Cohere2Engine(modelURL: tu, piecesURL: tu)
            for (label, audio, loc) in clips {
                // warm every graph once (function load + first-pass specialization)
                _ = try await plain.transcribe(audio: audio, locale: loc)
                _ = try await ts.transcribe(audio: audio, locale: loc)
                _ = try await ts.transcribe(audio: audio, locale: loc, wordTimestamps: true)
                var times: [[Double]] = [[], [], []]
                for _ in 0..<rounds {
                    var t0 = CFAbsoluteTimeGetCurrent()
                    _ = try await plain.transcribe(audio: audio, locale: loc)
                    times[0].append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                    t0 = CFAbsoluteTimeGetCurrent()
                    _ = try await ts.transcribe(audio: audio, locale: loc)
                    times[1].append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                    t0 = CFAbsoluteTimeGetCurrent()
                    _ = try await ts.transcribe(audio: audio, locale: loc, wordTimestamps: true)
                    times[2].append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                }
                func fmt(_ t: [Double]) -> String {
                    let s = t.sorted()
                    return String(format: "best %.0f ms, median %.0f ms", s[0], s[s.count / 2])
                }
                print("[cohere2 bench] \(tsName) \(label): published \(fmt(times[0])) | -ts plain \(fmt(times[1]))"
                      + " | -ts timestamps \(fmt(times[2]))")
            }
        }
    }
}

