import XCTest
@testable import VoixfulEngine

/// The host replay of the 0.x step loop's stop rules over a v2 loop graph's tokens.
final class LoopDecodeTests: XCTestCase {
    func testStopsAtAnyEndToken() {
        XCTAssertEqual(LoopDecode.replayGreedy([5, 6, 9, 7], eos: [9], maxNew: 10), [5, 6])
        XCTAssertEqual(LoopDecode.replayGreedy([5, 8, 7], eos: [9, 8], maxNew: 10), [5])
        XCTAssertEqual(LoopDecode.replayGreedy([9], eos: [9], maxNew: 10), [])
    }

    func testCap() {
        XCTAssertEqual(LoopDecode.replayGreedy([1, 2, 3, 4, 5], eos: [9], maxNew: 3), [1, 2, 3])
    }

    func testRepetitionGuardKeepsOneCycle() {
        // 32 kept tokens of period 2 ([1, 2] x 16) then more: the 0.x loop returns
        // the 32 minus (32 - period) = the first 2 when it checks before appending
        // the 33rd token.
        let stream: [Int32] = (0..<40).map { $0 % 2 == 0 ? 1 : 2 }
        XCTAssertEqual(LoopDecode.replayGreedy(stream, eos: [9], maxNew: 400), [1, 2])
        // a prefix before the cycle is kept
        let s2: [Int32] = [7, 8] + Array(repeating: Int32(3), count: 40)
        XCTAssertEqual(LoopDecode.replayGreedy(s2, eos: [9], maxNew: 400), [7, 8, 3])
    }

    func testQwen3AudioTokens() {
        // upstream _get_feat_extract_output_lengths
        for (n, t) in [(0, 0), (1, 1), (99, 13), (100, 13), (101, 14), (550, 72), (1002, 131), (2570, 334), (3000, 390)] {
            XCTAssertEqual(Qwen3ASREngine.audioTokens(melFrames: n), t, "frames \(n)")
        }
    }
}
