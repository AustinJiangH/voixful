// Granite NAR edit-bucket choice: v2 assets offer several text buckets per
// window (`text_buckets` in granite.json); the engine runs the smallest one
// that holds the slotted hypothesis. Older assets list one bucket.

import XCTest
@testable import VoixfulEngine

final class GraniteNARBucketTests: XCTestCase {
    func testSmallestBucketThatFits() {
        let w = GraniteNAREngine.Window(frames: 1400, audioLen: 280, textBucket: 280, textBuckets: [64, 128, 280])
        XCTAssertEqual(w.bucket(for: 8), 64)
        XCTAssertEqual(w.bucket(for: 64), 64)
        XCTAssertEqual(w.bucket(for: 99), 128)
        XCTAssertEqual(w.bucket(for: 129), 280)
        XCTAssertEqual(w.editName(bucket: w.bucket(for: 99)), "edit_280_128")
    }

    func testSingleBucketAssetKeepsItsEditFunction() {
        let w = GraniteNAREngine.Window(frames: 800, audioLen: 160, textBucket: 160, textBuckets: [160])
        XCTAssertEqual(w.bucket(for: 61), 160)
        XCTAssertEqual(w.editName, "edit_160_160")
    }
}
