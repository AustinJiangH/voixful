// Registry metadata on ModelBackend — no model needed, runs in CI always.

import XCTest
@testable import VoixfulEngine

final class BackendMetadataTests: XCTestCase {
    func testSinglePassWindowSeconds() {
        // Streaming backend has no window.
        XCTAssertNil(ModelBackend.nemotron.singlePassWindowSeconds)

        // Full-context backends: the effective single-pass window (min of
        // encoder window and decoder token cap). Must match each engine's
        // maxAudioSamples / 16 000.
        XCTAssertEqual(ModelBackend.parakeet.singlePassWindowSeconds, 30)
        XCTAssertEqual(ModelBackend.cohere.singlePassWindowSeconds, 15)
        XCTAssertEqual(ModelBackend.granite.singlePassWindowSeconds, 32)
        XCTAssertEqual(ModelBackend.canary.singlePassWindowSeconds, 36)
        XCTAssertEqual(ModelBackend.granite5.singlePassWindowSeconds, 36)
        XCTAssertEqual(ModelBackend.cohere2.singlePassWindowSeconds, 35)
    }

    func testEveryBackendIsClassified() {
        // Every case has a deliberately chosen window: nil only for the
        // streaming backend, else a positive single-pass length. The expected
        // table must list every case, so a new backend fails here until its
        // window is decided (and its value checked).
        let expected: [ModelBackend: Double?] = [
            .nemotron: nil, .parakeet: 30, .cohere: 15, .granite: 32, .canary: 36,
            .whisper: 30, .qwen3: 30, .turboctc: 30, .granite5: 36, .cohere2: 35,
        ]
        XCTAssertEqual(Set(expected.keys), Set(ModelBackend.allCases), "a backend is missing from the table")
        for backend in ModelBackend.allCases {
            let window = backend.singlePassWindowSeconds
            XCTAssertEqual(window, expected[backend] ?? nil, "\(backend)")
            if backend == .nemotron {
                XCTAssertNil(window, "streaming backend has no single-pass window")
            } else {
                XCTAssertGreaterThan(window ?? 0, 0, "\(backend) needs a positive window")
            }
        }
    }
}
