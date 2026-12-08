// End-to-end backend tests across all three model architectures (Nemotron
// streaming RNN-T, Parakeet full-context TDT, Cohere AED).
//
// These need the real `.aimodel` assets, which are large and not in the repo, so
// they are GATED on the `VOIXFUL_TEST_MODELS_DIR` environment variable and skip
// otherwise (a normal `swift test` skips them). Run with:
//
//   VOIXFUL_TEST_MODELS_DIR=/path/to/models swift test --filter BackendIntegration
//
// The dir is expected to contain the palette4 variants, each self-contained
// (pieces.txt bundled inside the .aimodel dir):
//   nemotron-speech-streaming-en-0.6b-palette4.aimodel
//   parakeet-tdt-0.6b-v3-palette4.aimodel
//   cohere-transcribe-03-2026-palette4.aimodel
//   qwen3-asr-0.6b-palette4.aimodel / qwen3-asr-1.7b-palette4.aimodel
//   cohere-transcribe-2.0-nano-palette8.aimodel / cohere-transcribe-2.0-palette8.aimodel

import AVFoundation
import XCTest
@testable import VoixfulEngine

final class BackendIntegrationTests: XCTestCase {

    // Verbose asset names (full HF model id + precision); each is self-contained
    // with a bundled pieces.txt.
    static let nemotron = "nemotron-speech-streaming-en-0.6b-palette4.aimodel"
    static let parakeet = "parakeet-tdt-0.6b-v3-palette4.aimodel"
    static let cohere = "cohere-transcribe-03-2026-palette4.aimodel"
    static let qwen3_06 = "qwen3-asr-0.6b-palette4.aimodel"
    static let qwen3_17 = "qwen3-asr-1.7b-palette4.aimodel"
    static let cohere2Nano = "cohere-transcribe-2.0-nano-palette8.aimodel"
    static let cohere2 = "cohere-transcribe-2.0-palette8.aimodel"
    /// The published Parakeet v3 build, which ships the CPU-decode sidecar
    /// (`<asset>.transducer.bin`) — the only thing vocab is validated against
    /// since the engine went vocab-agnostic.
    static let parakeetWithSidecar = "parakeet-tdt-0.6b-v3-palette4-30s.aimodel"

    private func modelsDir() throws -> URL {
        guard let d = ProcessInfo.processInfo.environment["VOIXFUL_TEST_MODELS_DIR"], !d.isEmpty else {
            throw XCTSkip("set VOIXFUL_TEST_MODELS_DIR to run the backend integration tests")
        }
        return URL(fileURLWithPath: d)
    }

    private func require(_ url: URL) throws {
        if !FileManager.default.fileExists(atPath: url.path) {
            throw XCTSkip("asset not present: \(url.lastPathComponent)")
        }
    }

    /// `fixtures/sample.wav` decoded to 16 kHz mono Float (the same clip the CLI uses).
    private func sampleAudio() throws -> [Float] {
        // #filePath: Tests/VoixfulEngineTests/<this>.swift -> repo root/fixtures/sample.wav
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let wav = root.appendingPathComponent("fixtures/sample.wav")
        try require(wav)
        let file = try AVAudioFile(forReading: wav)
        guard
            let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                    channels: 1, interleaved: false),
            let conv = AVAudioConverter(from: file.processingFormat, to: fmt),
            let inBuf = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                         frameCapacity: AVAudioFrameCount(file.length))
        else { throw XCTSkip("could not set up audio decode") }
        try file.read(into: inBuf)
        let cap = AVAudioFrameCount(Double(inBuf.frameLength) * 16_000
            / file.processingFormat.sampleRate) + 1024
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: cap) else {
            throw XCTSkip("could not allocate output buffer")
        }
        var fed = false
        var err: NSError?
        _ = conv.convert(to: outBuf, error: &err) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return inBuf
        }
        if let err { throw err }
        let n = Int(outBuf.frameLength)
        guard let ch = outBuf.floatChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: ch[0], count: n))
    }

    func testBackendAutoDetection() throws {
        let dir = try modelsDir()
        for (file, expected): (String, ModelBackend) in [
            (Self.nemotron, .nemotron),
            (Self.parakeet, .parakeet),
            (Self.cohere, .cohere),
        ] {
            let url = dir.appendingPathComponent(file)
            try require(url)
            XCTAssertEqual(try ModelBackend.detect(modelURL: url), expected,
                           "auto-detect for \(file)")
        }
    }

    /// A wrong-size vocab must fail loudly (vocab mismatch), not detokenize to
    /// garbage — load the Parakeet model with Nemotron's 1024-piece vocab.
    func testWrongVocabRejected() async throws {
        let dir = try modelsDir()
        let model = dir.appendingPathComponent(Self.parakeetWithSidecar)
        try require(URL(fileURLWithPath: model.path + ".transducer.bin"))
        // Nemotron's 1024-piece vocab, bundled inside the Nemotron asset.
        let wrongPieces = dir.appendingPathComponent(Self.nemotron)
            .appendingPathComponent("pieces.txt")
        try require(model)
        try require(wrongPieces)
        do {
            _ = try await ParakeetTDTEngine(modelURL: model, piecesURL: wrongPieces)
            XCTFail("expected a vocab-mismatch error")
        } catch {
            XCTAssertTrue("\(error)".contains("vocab mismatch"), "got: \(error)")
        }
    }

    func testNemotronStreamingTranscribes() async throws {
        let dir = try modelsDir()
        let model = dir.appendingPathComponent(Self.nemotron)
        try require(model)   // bundled pieces.txt is resolved by NemotronStreamingEngine
        // The streaming feed() path (Swift-computed mel) — what `voixful
        // transcribe --streaming` uses. The batch `transcribe(audio:)` needs the
        // baked `preprocess_audio`, which the convert-pipeline palette4 lacks.
        let asr = try await NemotronStreamingEngine(modelURL: model)
        await asr.start()
        _ = try await asr.feed(sampleAudio())
        let transcript = try await asr.finish()
        XCTAssertTrue(transcript.text.lowercased().contains("fox"),
                      "nemotron transcript should contain 'fox': '\(transcript.text)'")
    }

    func testParakeetTranscribes() async throws {
        let dir = try modelsDir()
        let model = dir.appendingPathComponent(Self.parakeet)
        try require(model)
        let engine = try await ParakeetTDTEngine(
            modelURL: model, piecesURL: model.appendingPathComponent("pieces.txt"))
        let text = try await engine.transcribe(audio: sampleAudio()).text
        XCTAssertTrue(text.lowercased().contains("quick brown fox"),
                      "parakeet transcript: '\(text)'")
    }

    func testCohereTranscribes() async throws {
        let dir = try modelsDir()
        let model = dir.appendingPathComponent(Self.cohere)
        try require(model)
        let engine = try await CohereTranscribeEngine(
            modelURL: model, piecesURL: model.appendingPathComponent("pieces.txt"))
        let text = try await engine.transcribe(audio: sampleAudio()).text
        XCTAssertTrue(text.lowercased().contains("quick brown fox"),
                      "cohere transcript: '\(text)'")
    }

    /// Both Qwen3-ASR sizes run through the one manifest-driven engine; each
    /// skips independently when its asset is absent.
    func testQwen3ASRTranscribes() async throws {
        let dir = try modelsDir()
        var ran = 0
        for file in [Self.qwen3_06, Self.qwen3_17] {
            let model = dir.appendingPathComponent(file)
            guard FileManager.default.fileExists(atPath: model.path) else { continue }
            XCTAssertEqual(try ModelBackend.detect(modelURL: model), .qwen3, "auto-detect for \(file)")
            let engine = try await Qwen3ASREngine(modelURL: model, piecesURL: model)
            let audio = try sampleAudio()
            let text = try await engine.transcribe(audio: audio).text
            // The tail too: an fp16 (ANE/GPU) audio encoder keeps "quick brown fox"
            // but turns "a test of the speech" into "the death of the" (0.6B) or
            // empties the transcript (1.7B).
            XCTAssertTrue(text.lowercased().contains("quick brown fox"),
                          "\(file) transcript: '\(text)'")
            XCTAssertTrue(text.lowercased().contains("test of the speech recognition"),
                          "\(file) transcript: '\(text)'")
            // Second pass = warm (functions loaded): the per-utterance latency.
            let t0 = Date()
            let warm = try await engine.transcribe(audio: audio).text
            print(String(format: "[qwen3] %@ warm pass %.2fs", file, Date().timeIntervalSince(t0)))
            XCTAssertEqual(warm, text, "\(file): warm pass must match the cold pass")
            ran += 1
        }
        if ran == 0 { throw XCTSkip("no Qwen3-ASR asset present") }
    }

    /// Both Cohere Transcribe 2 sizes run through the one manifest-driven
    /// engine; each skips independently when its asset is absent.
    func testCohere2Transcribes() async throws {
        let dir = try modelsDir()
        var ran = 0
        for file in [Self.cohere2Nano, Self.cohere2] {
            let model = dir.appendingPathComponent(file)
            guard FileManager.default.fileExists(atPath: model.path) else { continue }
            XCTAssertEqual(try ModelBackend.detect(modelURL: model), .cohere2, "auto-detect for \(file)")
            let engine = try await Cohere2Engine(modelURL: model, piecesURL: model)
            let audio = try sampleAudio()
            let text = try await engine.transcribe(audio: audio, locale: Locale(identifier: "en-US")).text
            XCTAssertEqual(text, "The quick brown fox jumps over the lazy dog. "
                           + "This is a test of the speech recognition system.", "\(file)")
            // auto-detect (no locale) reproduces it on this clip too
            let auto = try await engine.transcribe(audio: audio).text
            XCTAssertEqual(auto, text, "\(file): auto-detect")
            // too short for two mel frames -> empty, not a hallucination
            let tiny = try await engine.transcribe(audio: [Float](repeating: 0, count: 200)).text
            XCTAssertEqual(tiny, "", "\(file): sub-frame clip")
            // digital silence (muted / permission-denied mic) -> empty, as upstream
            let silent = try await engine.transcribe(
                audio: [Float](repeating: 0, count: 80_000), locale: Locale(identifier: "en-US")).text
            XCTAssertEqual(silent, "", "\(file): digital silence")
            // Near-silence with a lone transient: per-feature normalization
            // blows these 1-4 frames up to +-20 sigma against a flat floor and
            // Nano hallucinated a sentence on each; upstream returns nothing.
            let en = Locale(identifier: "en-US")
            let lsb: Float = 1.0 / 32_768
            for (label, sample, value) in [("1-LSB click mid-clip", 40_000, lsb), ("1-LSB click at 0", 0, lsb),
                                           ("-60 dBFS click", 40_000, 1e-3)] {
                var x = [Float](repeating: 0, count: 80_000)
                x[sample] = value
                for loc in [en, Locale.autoDetect] {
                    let t = try await engine.transcribe(audio: x, locale: loc).text
                    XCTAssertEqual(t, "", "\(file): \(label) [\(loc.identifier)]")
                }
            }
            let dc = try await engine.transcribe(audio: [Float](repeating: lsb, count: 80_000), locale: en).text
            XCTAssertEqual(dc, "", "\(file): 1-LSB DC offset")
            // ...while very quiet real speech still transcribes: the fixture
            // scaled to an 8e-6 peak (well below one 16-bit LSB).
            let peak = audio.map(abs).max() ?? 1
            let quiet = try await engine.transcribe(audio: audio.map { $0 / peak * 8e-6 }, locale: en).text
            XCTAssertTrue(quiet.contains("lazy dog") && quiet.contains("speech recognition"),
                          "\(file): quiet speech (peak 8e-6): \(quiet)")
            // ...and so does one second of speech padded with digital zeros.
            var padded = [Float](repeating: 0, count: 80_000)
            padded.replaceSubrange(40_000..<56_000, with: audio[9_600..<25_600])
            let word = try await engine.transcribe(audio: padded, locale: en).text
            XCTAssertTrue(word.lowercased().contains("fox"), "\(file): speech in digital zeros: \(word)")
            ran += 1
        }
        if ran == 0 { throw XCTSkip("no Cohere Transcribe 2 asset present") }
    }
}
