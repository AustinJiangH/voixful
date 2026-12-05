// Granite Speech 5 host geometry — pure functions, no asset needed. These must
// agree with the HF feature extractor / projector (and the converter's
// `enc_frames_for_samples` / `audio_tokens`), or the prompt splices the wrong
// number of audio rows.

import XCTest
@testable import VoixfulEngine

final class Granite5Tests: XCTestCase {
    func testEncoderFramesMatchFeatureExtractor() {
        // (samples/160 + 1) mel frames, odd last frame dropped, stacked in pairs.
        XCTAssertEqual(Granite5Engine.encoderFrames(samples: 88_000), 275)    // 5.5 s fixture
        XCTAssertEqual(Granite5Engine.encoderFrames(samples: 399_048), 1247)  // 24.94 s upstream sample
        XCTAssertEqual(Granite5Engine.encoderFrames(samples: 159), 0)
        XCTAssertEqual(Granite5Engine.encoderFrames(samples: 160), 1)
    }

    func testAudioRowsMatchProjector() {
        // ceil(frames / 15) windows × 3 queries — the HF reference row counts.
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 275), 57)
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 1247), 252)
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 15), 3)
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 16), 6)
        // Full windows as exported (granite5.json audio_rows): 400/1000/1800.
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 400), 81)
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 1000), 201)
        XCTAssertEqual(Granite5Engine.audioRows(encFrames: 1800), 360)
    }

    func testSinglePassWindowMatchesLargestWindow() throws {
        // The registry hint must agree with what the engine actually accepts in
        // one pass: the largest window minus the stft reflect tail (35.984 s),
        // to within one 10 ms hop of rounding.
        let engineMax = Double(Granite5Engine.defaultLargestWindowSamples - Granite5Engine.reflectTail) / 16_000
        let hint = try XCTUnwrap(ModelBackend.granite5.singlePassWindowSeconds)
        XCTAssertEqual(hint, engineMax, accuracy: Double(Granite5Engine.hop) / 16_000 * 2)
        // And the largest window really is the converter's 1800-frame one.
        XCTAssertEqual(Granite5Engine.encoderFrames(samples: Granite5Engine.defaultLargestWindowSamples), 1800)
    }
}
