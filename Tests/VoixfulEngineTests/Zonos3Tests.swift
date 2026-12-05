// ZONOS3-Mini (TTS) host pieces — no asset needed except where noted:
// tokenizer ids and prompt layouts against goldens dumped from the upstream
// Python (fixtures/zonos3_goldens.json, convert/zonos3-mini/zonos3_convert/goldens.py),
// the delay pattern, sampler determinism, the streaming decode schedule, the host
// iSTFT stream's chunking invariance, and TTS/STT detection + registry separation.

import XCTest
@testable import VoixfulEngine
import VoixfulSynthesis

final class Zonos3Tests: XCTestCase {
    private static let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    private struct Goldens: Decodable {
        struct Tok: Decodable { let text: String; let ids: [Int] }
        struct Prompt: Decodable {
            let text: String
            let voice: String
            let rate_bucket: Int?
            let rows: [[Int32]]
            let speaker_row: Int
            let condition_start: Int
            let condition_values: [Int]
        }
        let tokenizer: [Tok]
        let prompts: [Prompt]
    }

    private func goldens() throws -> Goldens {
        let url = Self.repoRoot.appendingPathComponent("fixtures/zonos3_goldens.json")
        guard let data = try? Data(contentsOf: url) else { throw XCTSkip("fixtures/zonos3_goldens.json missing") }
        return try JSONDecoder().decode(Goldens.self, from: data)
    }

    /// A converted asset (VOIXFUL_TTS_MODEL) or a bare tokenizer.json (ZONOS3_TOKENIZER).
    private func tokenizerURL() throws -> URL {
        let env = ProcessInfo.processInfo.environment
        if let t = env["ZONOS3_TOKENIZER"] { return URL(fileURLWithPath: t) }
        if let m = env["VOIXFUL_TTS_MODEL"] { return URL(fileURLWithPath: m).appendingPathComponent("tokenizer.json") }
        throw XCTSkip("set VOIXFUL_TTS_MODEL (a zonos3 .aimodel) or ZONOS3_TOKENIZER to run tokenizer tests")
    }

    static let silence = [1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337]

    // MARK: tokenizer

    func testTokenizerMatchesHuggingFace() throws {
        let g = try goldens()
        let tok = try Zonos3Tokenizer(url: try tokenizerURL())
        for t in g.tokenizer {
            XCTAssertEqual(tok.encodeRaw(t.text), t.ids, "ids differ for \(t.text.debugDescription)")
        }
    }

    func testTextIDsWrapWithBosEosAndOffset() throws {
        let tok = try Zonos3Tokenizer(url: try tokenizerURL())
        let raw = tok.encodeRaw("Hello there.")
        XCTAssertEqual(tok.textIDs("Hello there."), [2] + raw.map { $0 + 4 } + [3])
    }

    // MARK: prompt layout

    func testPromptLayoutMatchesUpstreamPlan() throws {
        let g = try goldens()
        for p in g.prompts {
            // the text ids are the golden's text column between the condition rows and the silence rows
            let textIDs = p.rows[(p.condition_start + 3)..<(p.rows.count - 3)].map { Int($0[10]) }
            let layout = Zonos3Prompt.layout(textIDs: textIDs, silenceFrame: Self.silence)
            XCTAssertEqual(layout.rows, p.rows, "prompt rows for \(p.text)")
            XCTAssertEqual(layout.speakerRow, p.speaker_row)
            XCTAssertEqual(layout.conditionStart, p.condition_start)
            XCTAssertEqual(layout.prefillRows, 3)
            // the engine's condition handling reproduces upstream's condition values (unknown = the bucket
            // count, or the requested speaking-rate bucket)
            XCTAssertEqual(try Zonos3Engine.conditionValues(Self.conditions, speakingRateBucket: p.rate_bucket),
                           p.condition_values, "conditions for \(p.text) (rate bucket \(String(describing: p.rate_bucket)))")
        }
    }

    /// The asset's condition spec (zonos3.json "conditions"; edges trimmed: only the counts matter here).
    static let conditions: Zonos3Config.Conditions = try! JSONDecoder().decode(
        Zonos3Config.Conditions.self,
        from: Data(#"{"names": ["loudness", "fmax", "speaking_rate"], "bucket_counts": [10, 10, 30], "edges": {"speaking_rate": [6.546, 8.182]}}"#.utf8))

    func testConditionValuesRejectOutOfRangeBuckets() {
        XCTAssertEqual(try Zonos3Engine.conditionValues(Self.conditions, speakingRateBucket: nil), [10, 10, 30])
        XCTAssertEqual(try Zonos3Engine.conditionValues(Self.conditions, speakingRateBucket: 0), [10, 10, 0])
        XCTAssertEqual(try Zonos3Engine.conditionValues(Self.conditions, speakingRateBucket: 29), [10, 10, 29])
        for bad in [-1, 30, 31] {
            XCTAssertThrowsError(try Zonos3Engine.conditionValues(Self.conditions, speakingRateBucket: bad), "bucket \(bad)")
        }
    }

    func testPromptLayoutFromTextMatchesUpstream() throws {
        let g = try goldens()
        let tok = try Zonos3Tokenizer(url: try tokenizerURL())
        for p in g.prompts {
            XCTAssertEqual(Zonos3Prompt.layout(textIDs: tok.textIDs(p.text), silenceFrame: Self.silence).rows, p.rows)
        }
    }

    func testSpeakingRateBucketsBisectRight() {
        let edges = [6.546, 8.182, 9.273]
        XCTAssertEqual(Zonos3Prompt.bucket(of: 1, edges: edges), 0)
        XCTAssertEqual(Zonos3Prompt.bucket(of: 6.546, edges: edges), 1)   // bisect_right: an edge goes up
        XCTAssertEqual(Zonos3Prompt.bucket(of: 9.0, edges: edges), 2)
        XCTAssertEqual(Zonos3Prompt.bucket(of: 50, edges: edges), 3)
    }

    // MARK: delay pattern

    func testShearUndelayRoundTrip() {
        let frames: [[Int32]] = (0..<7).map { f in (0..<10).map { Int32(f * 100 + $0) } }
        let rows = Zonos3Prompt.shear(frames, pad: 4097)
        XCTAssertEqual(rows.count, 7 + 9)
        XCTAssertEqual(rows[0], [0] + Array(repeating: 4097, count: 9))
        XCTAssertEqual(rows[9][9], 9)            // codebook 9 of frame 0 rides row 9
        XCTAssertEqual(rows[6][0], 600)          // codebook 0 is undelayed
        XCTAssertEqual(Zonos3Prompt.undelay(rows, start: 0, end: 7), frames)
        // a window: frames 2..<5
        XCTAssertEqual(Zonos3Prompt.undelay(rows, start: 2, end: 5), Array(frames[2..<5]))
        // past the buffer: padding
        XCTAssertEqual(Zonos3Prompt.undelay(Array(rows.prefix(8)), start: 0, end: 1)[0],
                       Array(frames[0].prefix(8)) + [4097, 4097])
    }

    func testSilenceRowsAreShearedWithoutTail() {
        let rows = Zonos3Prompt.silenceRows(frame: Self.silence, frames: 3, audioPad: 4097, textPad: 8196)
        XCTAssertEqual(rows.count, 3)
        XCTAssertEqual(rows[0], [1918] + Array(repeating: 4097, count: 9) + [8196])
        XCTAssertEqual(rows[2], [1918, 746, 3544] + Array(repeating: 4097, count: 7) + [8196])
    }

    // MARK: sampler

    private func randomLogits(_ seed: UInt64) -> [Float] {
        var rng = Zonos3RNG(seed: seed)
        return (0..<(10 * 4098)).map { _ in Float(rng.uniform() * 30 - 15) }
    }

    func testSamplerIsDeterministicPerSeed() {
        let logits = randomLogits(1)
        func run(_ seed: UInt64) -> [[Int32]] {
            var s = Zonos3Sampler(params: .upstream, seed: seed)
            var hist: [[Int32]] = []
            for _ in 0..<20 { hist.append(logits.withUnsafeBufferPointer { s.sample(logits: $0.baseAddress!, history: hist) }) }
            return hist
        }
        XCTAssertEqual(run(7), run(7))
        XCTAssertNotEqual(run(7), run(8))
    }

    func testSamplerNeverDrawsPadAndGreedyIsArgmax() {
        var logits = randomLogits(2)
        for cb in 0..<10 { logits[cb * 4098 + 4097] = 1000 }   // pad would win if allowed
        var greedy = Zonos3SamplingParams.upstream
        greedy.temperature = 0
        var s = Zonos3Sampler(params: greedy, seed: 1)
        let row = logits.withUnsafeBufferPointer { s.sample(logits: $0.baseAddress!, history: []) }
        for cb in 0..<10 {
            let slice = Array(logits[(cb * 4098)..<(cb * 4098 + 4097)])
            XCTAssertEqual(Int(row[cb]), slice.indices.max { slice[$0] < slice[$1] }!)
        }
        var t = Zonos3Sampler(params: .upstream, seed: 3)
        for _ in 0..<50 {
            let r = logits.withUnsafeBufferPointer { t.sample(logits: $0.baseAddress!, history: []) }
            XCTAssertFalse(r.contains(4097))
        }
    }

    func testRepetitionPenaltyDemotesRecentCodes() {
        var logits = [Float](repeating: -10, count: 10 * 4098)
        for cb in 0..<10 { logits[cb * 4098 + 5] = 2.0; logits[cb * 4098 + 6] = 1.5 }
        var greedy = Zonos3SamplingParams.upstream
        greedy.temperature = 0
        var s = Zonos3Sampler(params: greedy, seed: 1)
        let hist: [[Int32]] = [Array(repeating: 5, count: 10)]
        let row = logits.withUnsafeBufferPointer { s.sample(logits: $0.baseAddress!, history: hist) }
        // codebooks 0..5 are penalized (2.0 / 2.4 < 1.5); 6..9 are not
        XCTAssertEqual(row, [6, 6, 6, 6, 6, 6, 5, 5, 5, 5])
    }

    // MARK: streaming decode schedule

    func testStreamPlanRampsWholeFrames() {
        var plan = Zonos3StreamPlan(prefill: 3, codebooks: 10)
        var buffer = Zonos3Prompt.silenceRows(frame: Self.silence, frames: 3, audioPad: 4097, textPad: 8196)
            .map { Array($0.prefix(10)) }
        var chunks: [Int] = []
        for i in 0..<120 {
            buffer.append((0..<10).map { Int32((i * 7 + $0) % 4096) })
            plan.observe(row: buffer.last!, bufferCount: buffer.count, eosFrame: nil)
            if let c = plan.next(buffer) { chunks.append(c.frames) }
        }
        // the first decode covers the 3 prefill frames + 1, then 2, 4, 8, 15, 15, ...
        XCTAssertEqual(Array(chunks.prefix(6)), [4, 2, 4, 8, 15, 15])
    }

    func testStreamPlanEarlyFirstFrameAndEOS() {
        var plan = Zonos3StreamPlan(prefill: 3, codebooks: 1)
        var buffer = Zonos3Prompt.silenceRows(frame: Self.silence, frames: 3, audioPad: 4097, textPad: 8196)
            .map { Array($0.prefix(10)) }
        buffer.append((0..<10).map { Int32(100 + $0) })
        plan.observe(row: buffer.last!, bufferCount: buffer.count, eosFrame: nil)
        let first = plan.next(buffer)
        XCTAssertEqual(first?.frames, 4)                       // decodable after ONE generated row
        XCTAssertEqual(first?.codes[3][0], 100)                // frame 3's semantic code
        XCTAssertEqual(first?.codes[3][1], -1)                 // its residuals are missing -> -1
        // EOA in codebook 0 at the next row ends the stream at that frame
        buffer.append([4096] + (1..<10).map { Int32(200 + $0) })
        plan.observe(row: buffer.last!, bufferCount: buffer.count, eosFrame: 1)
        XCTAssertEqual(plan.eos, 4)
        XCTAssertNil(plan.finish(buffer))                      // nothing past the EOS frame
    }

    // MARK: host iSTFT stream

    func testIstftStreamIsChunkingInvariant() {
        let mixer: [[Float]] = [(0..<127).map { $0 == 63 ? 0.7 : 0.001 * Float($0 % 5) },
                                (0..<127).map { $0 == 63 ? 0.3 : -0.001 * Float($0 % 3) }]
        var rng = Zonos3RNG(seed: 9)
        let cols = 40
        let y0 = (0..<(cols * 738)).map { _ in Float(rng.uniform() * 2 - 1) }
        let y1 = (0..<(cols * 2210)).map { _ in Float(rng.uniform() * 2 - 1) }
        var whole = Zonos3IstftStream(nFFTs: [736, 2208], hop: 184, mixer: mixer, maxLogMag: log(100))
        let a = whole.push(y0, y1, cols: cols) + whole.flush()
        var chunked = Zonos3IstftStream(nFFTs: [736, 2208], hop: 184, mixer: mixer, maxLogMag: log(100))
        var b: [Float] = []
        var c = 0
        for n in [1, 3, 16, 20] {
            b += chunked.push(Array(y0[(c * 738)..<((c + n) * 738)]), Array(y1[(c * 2210)..<((c + n) * 2210)]), cols: n)
            c += n
        }
        b += chunked.flush()
        XCTAssertEqual(a.count, cols * 184)
        XCTAssertEqual(b.count, a.count)
        for i in 0..<a.count { XCTAssertEqual(a[i], b[i], accuracy: 1e-4) }
    }

    func testResamplerLength() {
        var k = [Float](repeating: 0, count: 735 * (2 * 16 + 736))
        for i in 0..<735 { k[i * (2 * 16 + 736) + 16 + i] = 1 }    // a crude identity-ish kernel
        var r = Zonos3Resampler(kernel: k, orig: 736, new: 735, width: 16)
        var n = 0
        for _ in 0..<10 { n += r.push([Float](repeating: 0.5, count: 2944)).count }
        n += r.flush().count
        XCTAssertEqual(n, 2940 * 10)                            // 44160 -> 44100: 2944 in, 2940 out per frame
    }

    // MARK: TTS / STT separation

    func testSynthesisDetectionIsSeparateFromTranscription() throws {
        let tts: Set<String> = ["step_zonos3", "prefill_zonos3_32", "prefill_zonos3_8", "decode_zac_1", "decode_zac_15"]
        XCTAssertEqual(SynthesisBackend.classify(tts), .zonos3)
        let url = URL(fileURLWithPath: "/tmp/zonos3-mini.aimodel")
        XCTAssertThrowsError(try ModelBackend.requireTranscription(
            ModelBackend.AssetFunctions(names: tts, encodeHasStates: false), modelURL: url)) { error in
            XCTAssertTrue(error is NotATranscriptionModelError)
        }
        // STT assets are not TTS assets, and keep classifying as before
        for stt: Set<String> in [["encode_1000", "embed_256", "prefill_asr_160", "step_qwen3"],
                                 ["encode", "decode_x4"], ["encode_400", "step_granite5"], ["encode"]] {
            XCTAssertNil(SynthesisBackend.classify(stt))
            XCTAssertNoThrow(try ModelBackend.requireTranscription(
                ModelBackend.AssetFunctions(names: stt, encodeHasStates: false), modelURL: url))
        }
        XCTAssertFalse(ModelBackend.allCases.map(\.rawValue).contains("zonos3"))
    }

    func testTTSRegistryIsSeparateFromSTTRegistry() throws {
        XCTAssertFalse(ModelRegistry.bundled.models.contains { $0.backend == "zonos3" })
        let tts = SynthesisModelRegistry.bundled
        let z = try XCTUnwrap(tts.model(id: "zonos3-mini"))
        XCTAssertEqual(z.synthesisBackend, .zonos3)
        XCTAssertFalse(z.excludeFromDownloads)
        XCTAssertEqual(z.download.repo, "AustinJiangH/voixful-zonos3-mini")
        XCTAssertEqual(z.sampleRate, 44_100)
        XCTAssertEqual(z.voices, 27)
        XCTAssertTrue(tts.models.allSatisfy { $0.synthesisBackend != nil })
    }

    func testOutputStageGainAndLimiter() {
        let stage = Zonos3OutputStage(headroomDB: 3, limitDBFS: -1)
        let out = stage.apply([0.5, -0.5, 2.0, -2.0])
        XCTAssertEqual(out[0], 0.5 * pow(10, -3.0 / 20), accuracy: 1e-6)
        XCTAssertEqual(out[1], -out[0], accuracy: 1e-6)
        XCTAssertLessThan(out[2], 1.0)
        XCTAssertGreaterThan(out[2], stage.knee)
        XCTAssertEqual(out[3], -out[2], accuracy: 1e-6)
    }

    func testWAVEncoderHeader() {
        let d = WAVEncoder.data(samples: [0, 0.5, -1, 1], sampleRate: 44_100)
        XCTAssertEqual(d.count, 44 + 8)
        XCTAssertEqual(String(data: d.prefix(4), encoding: .ascii), "RIFF")
        XCTAssertEqual(String(data: d[8..<12], encoding: .ascii), "WAVE")
    }
}
