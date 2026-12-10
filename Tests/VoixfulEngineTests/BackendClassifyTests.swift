// Unit tests for ModelBackend.classify — pure function over function-name
// sets, no assets needed. Locks in the detection ordering so adding a new
// backend can't silently re-route an existing asset (the Granite rule matches
// FIRST because its encode_<F> functions are stateless like Parakeet's).

import XCTest
@testable import VoixfulEngine

final class BackendClassifyTests: XCTestCase {
    private func fns(_ names: Set<String>, encodeHasStates: Bool = false) -> ModelBackend.AssetFunctions {
        ModelBackend.AssetFunctions(names: names, encodeHasStates: encodeHasStates)
    }

    func testQwen3ByStepEntrypoint() {
        // Qwen3-ASR ships a distinct `step_qwen3` AR entrypoint; its stateless
        // encode_<T> functions must not shadow it down to Parakeet.
        XCTAssertEqual(
            ModelBackend.classify(fns(
                ["encode_1000", "embed_256", "prefill_asr_160", "step_qwen3"])),
            .qwen3)
    }

    func testLoopDecodeV2Assets() {
        // v2 assets have no step function: `decode_g5_<F>` / `decode_q3_<W>` (prefill +
        // in-graph decode loop) next to stateless `encode_<...>`. They must not fall
        // through to Parakeet or be claimed by Cohere's generic decode names.
        XCTAssertEqual(ModelBackend.classify(fns(["encode_400", "encode_1800", "decode_g5_400", "decode_g5_1800"])),
                       .granite5)
        XCTAssertEqual(ModelBackend.classify(fns(["encode_1200", "encode_3000", "decode_q3_1200", "decode_q3_3000"])),
                       .qwen3)
        // v3: per-window encode_<W> + prefill_q3_<W>, one shared `decode_q3` loop
        XCTAssertEqual(ModelBackend.classify(fns(["encode_1200", "encode_3000", "prefill_q3_1200",
                                                  "prefill_q3_3000", "decode_q3"])), .qwen3)
    }

    func testGranite5ByStepEntrypoint() {
        // Granite Speech 5 ships a distinct `step_granite5` AR entrypoint; its
        // stateless encode_<F>/embed/prefill_g5 functions must not fall through
        // to Parakeet, and the other SALM keys must not claim it.
        let g5: Set<String> = ["encode_400", "encode_1000", "encode_1800", "embed_128",
                               "prefill_g5_160", "prefill_g5_256", "prefill_g5_416", "step_granite5"]
        XCTAssertEqual(ModelBackend.classify(fns(g5)), .granite5)
        // ...and it can't shadow the neighbours: none of their assets carry it.
        XCTAssertEqual(
            ModelBackend.classify(fns(["encode_1000", "embed_256", "prefill_asr_160", "step_qwen3"])),
            .qwen3)
        XCTAssertEqual(ModelBackend.classify(fns(["encode_200", "edit_40_64"])), .granite)
        XCTAssertEqual(ModelBackend.classify(fns(["ctc_512", "ctc_1024"])), .turboctc)
    }

    func testCohere2ClaimedBeforeCohereDecodeRule() {
        // Cohere Transcribe 2 ships `step_cohere2`; its stateless encode_<F>
        // must not fall through to Parakeet, and it must not be confused with
        // the 03-2026 Cohere assets (decode_*), which never carry step_cohere2.
        XCTAssertEqual(
            ModelBackend.classify(fns(["encode_800", "encode_1600", "encode_3500", "step_cohere2"])),
            .cohere2)
        XCTAssertEqual(ModelBackend.classify(fns(["encode", "decode_x4", "project_cross_kv"])), .cohere)
    }

    func testCanaryByStepEntrypoint() {
        XCTAssertEqual(
            ModelBackend.classify(fns(
                ["encode_1000", "embed_256", "prefill_asr_160", "step_asr", "prefill_llm_256", "step_llm"])),
            .canary)
    }

    func testCanaryV2ByLoopEntrypoint() {
        XCTAssertEqual(
            ModelBackend.classify(fns(
                ["encode_1000", "encode_4000", "prefill_cq_1000", "prefill_cq_4000", "prefill_cqfmt_160",
                 "prefill_cqfmt_320", "decode_cq"])),
            .canary)
    }

    func testGraniteByEditEntrypoint() {
        XCTAssertEqual(
            ModelBackend.classify(fns(["encode_200", "encode_400", "edit_40_64", "edit_80_96"])),
            .granite)
    }

    func testCohereByAnyDecodeEntrypoint() {
        XCTAssertEqual(ModelBackend.classify(fns(["encode", "decode_x4", "project_cross_kv"])), .cohere)
        XCTAssertEqual(ModelBackend.classify(fns(["encode", "decode_step"])), .cohere)
    }

    func testNemotronByEncodeStates() {
        XCTAssertEqual(
            ModelBackend.classify(fns(["encode", "predict_step", "join"], encodeHasStates: true)),
            .nemotron)
    }

    func testParakeetFallback() {
        XCTAssertEqual(
            ModelBackend.classify(fns(["encode", "encode_125", "predict_step", "join", "project_enc"])),
            .parakeet)
    }
}
