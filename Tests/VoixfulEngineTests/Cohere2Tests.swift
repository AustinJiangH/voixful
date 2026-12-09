// Cohere Transcribe 2 host logic — pure functions, no asset needed: encoder
// geometry (must agree with HF `_get_subsampling_output_length` and the
// converter's `enc_frames`), locale -> prompt-language mapping, detection, and
// the CJK-aware LongForm join that mirrors upstream's chunk rejoin.

import XCTest
@testable import VoixfulEngine
import VoixfulFullContext
import VoixfulNemotronStreaming
import VoixfulSpeech

final class Cohere2Tests: XCTestCase {
    func testEncoderFramesMatchSubsampling() {
        // three k3/s2/p1 convs: (n - 1) / 2 + 1 each
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 550), 69)    // 5.5 s fixture
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 800), 100)
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 1600), 200)
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 3500), 438)  // t_max of the standard asset
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 2), 1)
        XCTAssertEqual(Cohere2Engine.encoderFrames(melFrames: 9), 2)
    }

    func testPromptLanguageMapping() {
        func lang(_ id: String?) -> String? {
            Cohere2Engine.promptLanguage(for: id.map { Locale(identifier: $0) })
        }
        XCTAssertEqual(lang("en-US"), "en")
        XCTAssertEqual(lang("de-DE"), "de")
        XCTAssertEqual(lang("pt-BR"), "pt")
        XCTAssertEqual(lang("ja"), "ja")
        XCTAssertEqual(lang("zh-Hans-CN"), "zh")
        XCTAssertEqual(lang("cmn-Hans-CN"), "zh")
        XCTAssertEqual(lang("el-GR"), "el")
        // explicit auto-detect tags, unsupported languages and no locale -> auto
        XCTAssertNil(lang("auto"))
        XCTAssertNil(lang("und"))
        XCTAssertNil(lang("mul"))
        XCTAssertNil(lang("ru-RU"))
        XCTAssertNil(lang("tr"))
        XCTAssertNil(lang(nil))
        XCTAssertEqual(Cohere2Engine.languages.count, 14)
    }

    func testAutoDetectIsTheSharedConvention() throws {
        // One source of truth (`Locale.autoDetectIdentifiers`); both
        // multilingual backends must actually accept `Locale.autoDetect` and
        // its aliases as "detect".
        XCTAssertEqual(Cohere2Engine.autoDetectTags, Locale.autoDetectIdentifiers)
        XCTAssertEqual(Language.autoDetectTags, Locale.autoDetectIdentifiers)
        XCTAssertTrue(Locale.autoDetect.isAutoDetect)
        XCTAssertFalse(Locale(identifier: "en-US").isAutoDetect)

        for id in Locale.autoDetectIdentifiers.sorted() + ["AUTO"] {
            let loc = Locale(identifier: id)
            XCTAssertTrue(loc.isAutoDetect, id)
            // Cohere 2: auto-detect prompt (<|unklang|>)
            XCTAssertNil(Cohere2Engine.promptLanguage(for: loc), id)
            XCTAssertTrue(Cohere2Engine.isSupported(loc), id)
            // Nemotron: the transcriber resolves the locale's BCP-47 tag the
            // same way its init does, and must not reject it.
            let resolved = try XCTUnwrap(Language.resolve(bcp47: loc.identifier(.bcp47)), id)
            XCTAssertTrue(resolved.autoDetect, id)
            XCTAssertNoThrow(try NemotronStreamingTranscriber(
                modelURL: URL(fileURLWithPath: "/dev/null"), locale: loc), id)
        }
        // ...while a language it does not know is still rejected by Nemotron
        XCTAssertThrowsError(try NemotronStreamingTranscriber(
            modelURL: URL(fileURLWithPath: "/dev/null"), locale: Locale(identifier: "xx-XX")))
    }

    func testUnsupportedLocaleFallsBackToAutoAndIsDiscoverable() {
        // Cohere 2 does not fail on a language outside its 14: it auto-detects
        // (documented), and `isSupported` lets a caller surface that.
        for id in ["ru-RU", "tr", "hi-IN"] {
            let loc = Locale(identifier: id)
            XCTAssertNil(Cohere2Engine.promptLanguage(for: loc), id)
            XCTAssertFalse(Cohere2Engine.isSupported(loc), id)
        }
        XCTAssertTrue(Cohere2Engine.isSupported(Locale(identifier: "de-DE")))
        // Cantonese maps to the single Chinese token
        XCTAssertEqual(Cohere2Engine.promptLanguage(for: Locale(identifier: "yue-HK")), "zh")
        XCTAssertTrue(Cohere2Engine.isSupported(Locale(identifier: "yue-HK")))
    }

    func testWarmUpAudioReachesTheEncoder() throws {
        // Resident warm-up must not be short-circuited by the no-signal guard
        // the way digital silence is.
        let audio = Cohere2Engine.warmUpAudio
        XCTAssertEqual(audio.count, 8_000)
        XCTAssertGreaterThan(audio.map(abs).max() ?? 0, 0)
        XCTAssertLessThanOrEqual(audio.map(abs).max() ?? 1, 1e-4)
        XCTAssertEqual(audio, Cohere2Engine.warmUpAudio)   // deterministic
    }

    func testUnrolledDecodeSelection() {
        let names = ["encode_800", "step_cohere2", "decode_k4", "decode_k8"]
        XCTAssertEqual(Cohere2Engine.pickUnroll(available: names, override: nil), 8, "largest K by default")
        XCTAssertEqual(Cohere2Engine.pickUnroll(available: names, override: "4"), 4)
        XCTAssertNil(Cohere2Engine.pickUnroll(available: names, override: "1"), "1 forces step_cohere2")
        XCTAssertNil(Cohere2Engine.pickUnroll(available: ["encode_800", "step_cohere2"], override: nil),
                     "pre-unroll assets keep the single-step decoder")
    }

    func testPrefillSelection() {
        XCTAssertEqual(Cohere2Engine.pickPrefill(available: ["decode_k8", "prefill_p6k8"]),
                       Cohere2Engine.Prefill(p: 6, k: 8))
        XCTAssertEqual(Cohere2Engine.pickPrefill(available: ["prefill_p6k8"])?.name, "prefill_p6k8")
        XCTAssertNil(Cohere2Engine.pickPrefill(available: ["decode_k8", "step_cohere2"]),
                     "companions without a prefill keep the plain unrolled decode")
        XCTAssertNil(Cohere2Engine.pickPrefill(available: ["prefill_pxk8", "prefill_p6k"]))
    }

    func testRepetitionCut() {
        let loop = [Int32](repeating: 0, count: 2) + (0..<16).flatMap { _ in [Int32(7), 9] }
        XCTAssertEqual(Cohere2Engine.repetitionCut(loop), [0, 0, 7, 9])
        XCTAssertNil(Cohere2Engine.repetitionCut((0..<40).map(Int32.init)))
        XCTAssertNil(Cohere2Engine.repetitionCut([Int32](repeating: 5, count: 31)), "needs a full window")
    }

    func testDetectedByStepEntrypoint() {
        let c2: Set<String> = ["encode_800", "encode_1600", "encode_3500", "step_cohere2"]
        XCTAssertEqual(ModelBackend.classify(.init(names: c2, encodeHasStates: false)), .cohere2)
    }

    func testSinglePassHintMatchesLargestWindow() throws {
        // 3500 mel frames x 160-sample hop = 35 s, upstream's max_audio_clip_s.
        XCTAssertEqual(try XCTUnwrap(ModelBackend.cohere2.singlePassWindowSeconds), 3500.0 * 160 / 16_000)
    }

    func testLongFormJoin() {
        XCTAssertEqual(LongForm.join("Hello world.", "Next part"), "Hello world. Next part")
        XCTAssertEqual(LongForm.join("", "  only tail "), "only tail")
        XCTAssertEqual(LongForm.join("head ", ""), "head")
        // Chinese / Japanese pieces join without a space (as upstream rejoins chunks)
        XCTAssertEqual(LongForm.join("今天天气很好。", "我们去公园吧"), "今天天气很好。我们去公园吧")
        XCTAssertEqual(LongForm.join("きょうは", "いい天気です"), "きょうはいい天気です")
        // Korean is written with spaces; mixed script boundaries keep the space
        XCTAssertEqual(LongForm.join("안녕하세요.", "반갑습니다"), "안녕하세요. 반갑습니다")
        XCTAssertEqual(LongForm.join("我用 Swift", "写代码"), "我用 Swift 写代码")
    }

    func testLossyDetokenizeKeepsTextAroundBrokenBytes() throws {
        // tokens: "Hi ", the three UTF-8 bytes of 你 as separate byte-fallback
        // tokens, a stray 0xFF, "!"
        let table: [[UInt8]] = [Array("Hi ".utf8), [0xE4], [0xBD], [0xA0], [0xFF], Array("!".utf8)]
        let json: [String: Any] = ["format": 1, "tokens_b64": table.map { Data($0).base64EncodedString() }]
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("cohere2-tokens-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let d = try GraniteBPEDetokenizer(tokensURL: url)

        XCTAssertEqual(d.decodeLossy([0, 1, 2, 3, 5]), "Hi 你!")           // byte tokens assemble
        XCTAssertEqual(d.decodeLossy([0, 1, 2, 3, 1, 2]), "Hi 你")         // cut mid-character
        XCTAssertEqual(d.decodeLossy([0, 4, 5]), "Hi !")                    // stray inner byte
        XCTAssertEqual(d.decodeLossy([0, 1, 5, 1, 2, 3]), "Hi !你")         // truncated lead mid-text
        XCTAssertEqual(d.decodeLossy([]), "")
        // strict decode (the other backends) is unchanged: all-or-nothing
        XCTAssertEqual(d.decode([0, 1, 2, 3, 5]), "Hi 你!")
        XCTAssertEqual(d.decode([0, 1, 2, 3, 1, 2]), "")
    }
}
