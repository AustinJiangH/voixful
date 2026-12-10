// Nemotron on REAL speech (regression for the dropped-words bug, 2026-12-10).
//
// The published Nemotron assets transcribed the synthetic `fixtures/sample.wav`
// almost perfectly but dropped whole phrases on real speech: FLEURS en_us row
// 110 came out as "Congress began. The obscenity. It specified that the FBI
// must. Pornography." Two causes: the engine fed non-overlapping mel chunks
// without NeMo's 9-frame pre-encode cache (16 mel frames of new audio lost per
// chunk), and whole-encoder palette4 weights moved the English encoder output
// by 78–95 % (relative L2). The v2 assets + engine path fix both.
//
// `NemotronChunkerTests` (no assets) pins the chunk contract. The asset tests
// are gated like BackendIntegrationTests: set VOIXFUL_TEST_MODELS_DIR to a dir
// holding the v2 assets. Fixture: `fixtures/fleurs-en_us-1671.wav`, FLEURS
// (google/fleurs, en_us test, id 1671), CC-BY-4.0 — see fixtures/README.md.

import AVFoundation
import XCTest
@testable import VoixfulEngine

final class NemotronChunkerTests: XCTestCase {
    /// Frame-major test frames whose every value is the frame index.
    private func frames(_ range: Range<Int>, nMels: Int = 4) -> [Float] {
        range.flatMap { [Float](repeating: Float($0), count: nMels) }
    }

    func testFirstChunkThenPreEncodeOverlap() {
        var c = NemotronChunker(nMels: 4, preEncode: 9)
        c.append(frames(0..<300))
        // First chunk (1120 ms tier): 105 frames, no pre-encode frames, nothing dropped.
        let f = c.nextFirst(melFrames: 105, final: false)!
        XCTAssertEqual(f.length, 105)
        XCTAssertEqual(f.validOut, 14)
        XCTAssertEqual(f.mel[0], 0); XCTAssertEqual(f.mel[104], 104)
        // Next chunk: the last 9 frames of the previous one, then 112 new frames.
        let n = c.next(melFrames: 121, shift: 112, final: false)!
        XCTAssertEqual(n.length, 121)
        XCTAssertEqual(n.validOut, 14)
        XCTAssertEqual((0..<121).map { n.mel[$0] }, (96..<217).map(Float.init))
        // Final short chunk: zero-padded, length/validOut mark the real part.
        let tail = c.next(melFrames: 121, shift: 112, final: true)!
        XCTAssertNil(c.next(melFrames: 121, shift: 112, final: false))
        XCTAssertEqual(tail.newFrames, 300 - 217)
        XCTAssertEqual(tail.length, 9 + 83)
        XCTAssertEqual(tail.validOut, NemotronChunker.validOut(melFrames: 92))
        XCTAssertEqual(c.pendingFrames, 0)
    }

    func testValidOutMatchesNeMoSubsampling() {
        // NeMo causal ConvSubsampling: floor(L/2)+1 three times, minus the 2
        // frames that belong to the pre-encode cache.
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 121), 14)   // 1120 ms
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 65), 7)     // 560 ms
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 25), 2)     // 160 ms
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 17), 1)     // 80 ms
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 9 + 112 * 24), 336)
        XCTAssertEqual(NemotronChunker.validOut(melFrames: 105, drop: 0), 14)
    }
}

final class NemotronRealSpeechTests: XCTestCase {
    /// Upstream NeMo fp32 streaming (1120 ms tier) on FLEURS en_us 1671.
    static let reference = "congress began funding the obscenity initiative in fiscal two thousand five "
        + "and specified that the fbi must devote ten agents to adult pornography"
    /// Allowed word errors against `reference` (the v2 assets make 0–1; the
    /// published palette4 asset made 13).
    static let maxWordErrors = 3

    static let assets: [(String, Language)] = [
        ("nemotron-speech-streaming-en-0.6b-v2.aimodel", .enUS),
        ("nemotron-3.5-asr-streaming-0.6b-v2.aimodel", .enUS),
    ]

    private func modelsDir() throws -> URL {
        guard let d = ProcessInfo.processInfo.environment["VOIXFUL_TEST_MODELS_DIR"], !d.isEmpty else {
            throw XCTSkip("set VOIXFUL_TEST_MODELS_DIR to run the Nemotron real-speech tests")
        }
        return URL(fileURLWithPath: d)
    }

    private func clip() throws -> [Float] {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let wav = root.appendingPathComponent("fixtures/fleurs-en_us-1671.wav")
        guard FileManager.default.fileExists(atPath: wav.path) else { throw XCTSkip("fixture missing") }
        let file = try AVAudioFile(forReading: wav)
        let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: buf)
        XCTAssertEqual(file.processingFormat.sampleRate, 16_000)
        return Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
    }

    static func words(_ s: String) -> [String] {
        s.lowercased().replacingOccurrences(of: "-", with: " ")
            .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "'")).inverted)
            .filter { !$0.isEmpty }
    }

    static func wordErrors(_ hyp: String, _ ref: String) -> Int {
        let h = words(hyp), r = words(ref)
        var d = Array(0...h.count)
        for i in 1...max(r.count, 1) where !r.isEmpty {
            var prev = d[0]; d[0] = i
            for j in stride(from: 1, through: h.count, by: 1) {
                let cur = d[j]
                d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] == h[j - 1] ? 0 : 1))
                prev = cur
            }
        }
        return d[h.count]
    }

    func testBatchAndStreamingOnRealSpeech() async throws {
        let dir = try modelsDir()
        let audio = try clip()
        var ran = 0
        for (name, lang) in Self.assets {
            let url = dir.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            ran += 1
            let engine = try await NemotronStreamingEngine(modelURL: url, language: lang, chunkSize: .ms1120)
            let batch = try await engine.transcribe(audio: audio).text
            XCTAssertLessThanOrEqual(Self.wordErrors(batch, Self.reference), Self.maxWordErrors, "\(name) batch: \(batch)")

            // Live path: 100 ms blocks through feed(), then finish().
            await engine.start()
            var off = 0
            while off < audio.count {
                _ = try await engine.feed(Array(audio[off..<min(off + 1600, audio.count)]))
                off += 1600
            }
            let live = try await engine.finish().text
            XCTAssertLessThanOrEqual(Self.wordErrors(live, Self.reference), Self.maxWordErrors, "\(name) live: \(live)")
            // The 1120 ms live tier and the batch windows are the same computation.
            XCTAssertEqual(Self.words(live), Self.words(batch), name)
        }
        if ran == 0 { throw XCTSkip("no v2 Nemotron asset in VOIXFUL_TEST_MODELS_DIR") }
    }

    func testWordErrorCounter() {
        XCTAssertEqual(Self.wordErrors(Self.reference, Self.reference), 0)
        XCTAssertEqual(Self.wordErrors("Congress began. The obscenity. It specified that the FBI must. Pornography.",
                                       Self.reference), 13)
    }
}
