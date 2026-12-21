// Compute placement defaults — pure env parsing, no asset needed. The unset
// default must be the GPU and must never resolve to the Neural Engine (the ANE
// path aborts inside MPSGraph on macOS 27.3 for the Cohere Transcribe 2 assets).

import XCTest
@testable import VoixfulEngine

final class ComputePlacementTests: XCTestCase {
    func testUnsetDefaultsToGPU() {
        XCTAssertEqual(ComputeKind.default, .gpu)
        XCTAssertEqual(ComputeKind.primary(env: [:]), .gpu)
        XCTAssertEqual(ComputeKind.decode(env: [:]), .gpu)
        XCTAssertNil(ComputeKind.decodeOverride(env: [:]))
    }

    func testUnsetNeverUsesNeuralEngineOrAuto() {
        let unset: [String: String] = [:]
        for kind in [ComputeKind.primary(env: unset), ComputeKind.decode(env: unset)] {
            XCTAssertNotEqual(kind, .ane)
            XCTAssertNotEqual(kind, .auto)
        }
        // Qwen3-ASR v1 keeps its CPU encoder (accuracy), still not the ANE.
        XCTAssertEqual(Qwen3ASREngine.v1EncodeComputeKind(env: unset), .cpu)
    }

    func testUnrecognizedValueFallsBackToGPU() {
        XCTAssertEqual(ComputeKind.primary(env: ["VOIXFUL_COMPUTE": ""]), .gpu)
        XCTAssertEqual(ComputeKind.primary(env: ["VOIXFUL_COMPUTE": "tpu"]), .gpu)
        XCTAssertEqual(ComputeKind.decode(env: ["VOIXFUL_COMPUTE_DECODE": "bogus"]), .gpu)
    }

    func testEnvOverridesParse() {
        XCTAssertEqual(ComputeKind(envValue: "gpu"), .gpu)
        XCTAssertEqual(ComputeKind(envValue: "GPU"), .gpu)
        XCTAssertEqual(ComputeKind(envValue: "cpu"), .cpu)
        XCTAssertEqual(ComputeKind(envValue: "ane"), .ane)
        XCTAssertEqual(ComputeKind(envValue: "neuralEngine"), .ane)
        XCTAssertEqual(ComputeKind(envValue: "neural-engine"), .ane)
        XCTAssertEqual(ComputeKind(envValue: "auto"), .auto)
        XCTAssertEqual(ComputeKind(envValue: "default"), .auto)
        XCTAssertEqual(ComputeKind(envValue: " cpu "), .cpu)
        XCTAssertNil(ComputeKind(envValue: nil))
    }

    func testPrimaryOverride() {
        XCTAssertEqual(ComputeKind.primary(env: ["VOIXFUL_COMPUTE": "ane"]), .ane)
        XCTAssertEqual(ComputeKind.primary(env: ["VOIXFUL_COMPUTE": "auto"]), .auto)
        XCTAssertEqual(ComputeKind.primary(env: ["VOIXFUL_COMPUTE": "cpu"]), .cpu)
        XCTAssertEqual(Qwen3ASREngine.v1EncodeComputeKind(env: ["VOIXFUL_COMPUTE": "gpu"]), .gpu)
    }

    func testDecodeFollowsPrimaryUnlessOverridden() {
        XCTAssertEqual(ComputeKind.decode(env: ["VOIXFUL_COMPUTE": "cpu"]), .cpu)
        XCTAssertEqual(
            ComputeKind.decode(env: ["VOIXFUL_COMPUTE": "cpu", "VOIXFUL_COMPUTE_DECODE": "gpu"]), .gpu)
        XCTAssertEqual(ComputeKind.decode(env: ["VOIXFUL_COMPUTE_DECODE": "ane"]), .ane)
        XCTAssertEqual(ComputeKind.decodeOverride(env: ["VOIXFUL_COMPUTE_DECODE": "cpu"]), .cpu)
    }
}
