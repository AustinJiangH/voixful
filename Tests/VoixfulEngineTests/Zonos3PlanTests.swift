// ZONOS3-Mini (TTS) text planning, generation bookkeeping, audio helpers and the
// public synthesis API — no asset needed except where noted (VOIXFUL_TTS_MODEL).

import XCTest
@testable import VoixfulEngine
import VoixfulKit
import VoixfulSynthesis
@testable import VoixfulZonos3

final class Zonos3PlanTests: XCTestCase {
    /// A stand-in tokenizer: one token per grapheme (enough for planning invariants).
    private let perChar: (String) -> Int = { $0.count }

    // MARK: line breaks

    func testCollapseLineBreaksMatchesUpstream() {
        // upstream model/tests/test_textnorm_wrapper.py
        XCTAssertEqual(Zonos3Text.collapseLineBreaks("spend less.\n\nHunt’s Tolan"), "spend less. Hunt’s Tolan")
        XCTAssertEqual(Zonos3Text.collapseLineBreaks("Line one.\r\nLine two."), "Line one. Line two.")
        XCTAssertEqual(Zonos3Text.collapseLineBreaks("Tabbed.\tNext"), "Tabbed. Next")
        XCTAssertEqual(Zonos3Text.collapseLineBreaks("Three\n\n\nbreaks"), "Three breaks")
        XCTAssertEqual(Zonos3Text.collapseLineBreaks("a \n b"), "a b")
        for s in ["one line", "two  spaces", "  lead", "trail  ", "", "a b"] {
            XCTAssertEqual(Zonos3Text.collapseLineBreaks(s), s)
        }
    }

    // MARK: sentences

    func testSentencesSplitOnEndersAndKeepClosers() {
        XCTAssertEqual(Zonos3Text.sentences("Hello there. How are you? I'm fine!"),
                       ["Hello there.", "How are you?", "I'm fine!"])
        XCTAssertEqual(Zonos3Text.sentences("He said \"stop.\" Then he left. (It was late.) Next."),
                       ["He said \"stop.\"", "Then he left.", "(It was late.)", "Next."])
        XCTAssertEqual(Zonos3Text.sentences("Wait?! Really… Yes."), ["Wait?!", "Really…", "Yes."])
    }

    func testSentencesDoNotSplitDecimalsOrAbbreviations() {
        XCTAssertEqual(Zonos3Text.sentences("Version 3.5 is out. It costs $4.99 today."),
                       ["Version 3.5 is out.", "It costs $4.99 today."])
        XCTAssertEqual(Zonos3Text.sentences("Dr. Smith met Mr. Jones at St. Mary's. They talked."),
                       ["Dr. Smith met Mr. Jones at St. Mary's.", "They talked."])
        XCTAssertEqual(Zonos3Text.sentences("Bring fruit, e.g. apples, i.e. Fuji. Then leave."),
                       ["Bring fruit, e.g. apples, i.e. Fuji.", "Then leave."])
        XCTAssertEqual(Zonos3Text.sentences("J. R. R. Tolkien wrote it. The U.S. Army agreed."),
                       ["J. R. R. Tolkien wrote it.", "The U.S. Army agreed."])
        XCTAssertEqual(Zonos3Text.sentences("See No. 5 and Fig. 3 for details. Done."),
                       ["See No. 5 and Fig. 3 for details.", "Done."])
        // "no." before a word is a sentence end; a lowercase continuation is not
        XCTAssertEqual(Zonos3Text.sentences("He said no. Then he left."), ["He said no.", "Then he left."])
        XCTAssertEqual(Zonos3Text.sentences("Apples, pears etc. and more. Fine."), ["Apples, pears etc. and more.", "Fine."])
    }

    func testSentencesHandleCJKAndOtherScripts() {
        XCTAssertEqual(Zonos3Text.sentences("今天天气很好。我们去公园吧！你来吗？"), ["今天天气很好。", "我们去公园吧！", "你来吗？"])
        XCTAssertEqual(Zonos3Text.sentences("「行こう。」と彼は言った。"), ["「行こう。」", "と彼は言った。"])
        XCTAssertEqual(Zonos3Text.sentences("东京很大。 Tokyo is big."), ["东京很大。", "Tokyo is big."])
        XCTAssertEqual(Zonos3Text.sentences("मैं घर जा रहा हूँ। तुम आओ।"), ["मैं घर जा रहा हूँ।", "तुम आओ।"])
    }

    func testSentencesWithoutPunctuationIsOnePiece() {
        XCTAssertEqual(Zonos3Text.sentences("no punctuation at all here"), ["no punctuation at all here"])
        XCTAssertEqual(Zonos3Text.sentences("  trailing text without end  "), ["trailing text without end"])
        XCTAssertEqual(Zonos3Text.sentences(""), [])
    }

    // MARK: plan

    func testPlanMergesVeryShortSentencesIntoANeighbour() {
        let tokens: (String) -> Int = { $0.split(separator: " ").count }   // one token per word
        // a short sentence joins the NEXT one
        XCTAssertEqual(Zonos3Text.plan("Yes. I will come tomorrow morning.", maxTokens: 160, tokens: tokens),
                       ["Yes. I will come tomorrow morning."])
        // a trailing short sentence joins the previous one
        XCTAssertEqual(Zonos3Text.plan("I will come tomorrow morning. Okay, thanks.", maxTokens: 160, tokens: tokens),
                       ["I will come tomorrow morning. Okay, thanks."])
        // ordinary sentences stay separate generations
        XCTAssertEqual(Zonos3Text.plan("The library opens at nine. Most visitors read newspapers there.",
                                       maxTokens: 160, tokens: tokens),
                       ["The library opens at nine.", "Most visitors read newspapers there."])
        // alone, a short text is still spoken (the documented limitation)
        XCTAssertEqual(Zonos3Text.plan("Yes.", maxTokens: 160, tokens: tokens), ["Yes."])
        // CJK pieces join without a space
        XCTAssertEqual(Zonos3Text.plan("好的。我们明天早上八点在火车站见面。", maxTokens: 160, tokens: { $0.count / 3 }),
                       ["好的。我们明天早上八点在火车站见面。"])
        // line breaks collapse before planning
        XCTAssertEqual(Zonos3Text.plan("The library opens at nine.\n\nMost visitors\nread newspapers there.",
                                       maxTokens: 160, tokens: tokens),
                       ["The library opens at nine.", "Most visitors read newspapers there."])
    }

    func testPlanDoesNotMergePastTheTokenLimit() {
        let tokens: (String) -> Int = { $0.split(separator: " ").count }
        let long = "Every " + Array(repeating: "word", count: 8).joined(separator: " ") + "."
        let out = Zonos3Text.plan("Yes. " + long, maxTokens: 9, tokens: tokens)
        XCTAssertEqual(out, ["Yes.", long])
    }

    func testHardSplitOfAnUnbrokenLongStringByTokenCount() {
        let text = String(repeating: "春天来了公园里的花都开了孩子们在草地上奔跑", count: 40)   // 840 chars, no breaks
        let tokens: (String) -> Int = { ($0.count + 1) / 2 }                             // 2 chars per token
        let pieces = Zonos3Text.plan(text, maxTokens: 160, tokens: tokens)
        XCTAssertGreaterThan(pieces.count, 1)
        XCTAssertTrue(pieces.allSatisfy { tokens($0) <= 160 }, "\(pieces.map(tokens))")
        XCTAssertEqual(pieces.joined(), text)                                             // nothing lost or added
        XCTAssertTrue(pieces.dropLast().allSatisfy { tokens($0) >= 150 }, "pieces are filled close to the limit")
    }

    func testHardSplitPrefersWhitespaceAndPunctuation() {
        let words = (0..<60).map { "w\($0)" }.joined(separator: " ")
        let pieces = Zonos3Text.hardSplit(words, maxTokens: 50, tokens: perChar)
        XCTAssertTrue(pieces.allSatisfy { $0.count <= 50 })
        XCTAssertEqual(pieces.joined(separator: " "), words)                              // cuts fell on spaces
        let zh = String(repeating: "孩子们在草地上奔跑，", count: 12)
        let zp = Zonos3Text.hardSplit(zh, maxTokens: 25, tokens: perChar)
        XCTAssertTrue(zp.dropLast().allSatisfy { $0.hasSuffix("，") }, "\(zp)")
        XCTAssertEqual(zp.joined(), zh)
        // graphemes are never split (emoji with modifiers, combining marks)
        let g = String(repeating: "👍🏽é", count: 30)
        let gp = Zonos3Text.hardSplit(g, maxTokens: 7, tokens: perChar)
        XCTAssertEqual(gp.joined(), g)
        XCTAssertTrue(gp.allSatisfy { $0.count <= 7 })
    }

    // MARK: length cap

    func testFrameCapFormula() {
        // ceil(15 * bytes / rate) + margin
        XCTAssertEqual(Zonos3Text.frameCap(utf8Bytes: 4, slowestRate: 6.546, marginFrames: 15), 10 + 15)
        XCTAssertEqual(Zonos3Text.frameCap(utf8Bytes: 65, slowestRate: 6.546, marginFrames: 15), 149 + 15)
        XCTAssertEqual(Zonos3Text.frameCap(utf8Bytes: 0, slowestRate: 6.546, marginFrames: 15), 15)
        XCTAssertEqual(Zonos3Text.frameCap(utf8Bytes: 13, slowestRate: 6.5, marginFrames: 0), 30)   // exact: no round-up
        // digits and symbols count as the words they are read as
        XCTAssertEqual(Zonos3Text.spokenBytes("Yes."), 4)
        XCTAssertEqual(Zonos3Text.spokenBytes("555"), 3 + 3 * 4)
        XCTAssertEqual(Zonos3Text.spokenBytes("50%"), 3 + 2 * 4 + 5)
        XCTAssertEqual(Zonos3Text.spokenBytes("好的。"), 9)
        XCTAssertEqual(Zonos3Text.spokenBytes("٣"), 2)      // non-ASCII digits: plain bytes
    }

    // MARK: generation bookkeeping

    private static let silence = Zonos3Tests.silence
    private func prefill() -> [[Int32]] {
        Zonos3Prompt.silenceRows(frame: Self.silence, frames: 3, audioPad: 4097, textPad: 8196)
    }
    private func plan() -> Zonos3StreamPlan { Zonos3StreamPlan(prefill: 3, codebooks: 1) }
    private func row(_ i: Int) -> [Int32] { (0..<10).map { Int32((i * 37 + $0 * 11) % 4096) } }

    /// A classifier that calls a frame silent when its codebook-0 code is below 100.
    private func classifier() -> Zonos3SilenceClassifier {
        var w = [Int8](repeating: 0, count: 10 * 4096)
        for c in 0..<100 { w[c] = 127 }
        return Zonos3SilenceClassifier(weights: w, nCodebooks: 10, codebookSize: 4096, threshold: 100)
    }

    private func run(_ s: inout Zonos3SegmentState, rows: [[Int32]]) -> (chunks: [Int], stop: Zonos3SegmentState.Stop?) {
        var chunks: [Int] = []
        for r in rows {
            let (c, stop) = s.push(r)
            if let c { chunks.append(c.count) }
            if let stop { return (chunks, stop) }
        }
        return (chunks, nil)
    }

    func testSegmentStopsAtEndOfAudioAfterTheTail() {
        var s = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096, lengthCap: 500,
                                   budget: 1000)
        var rows = (0..<20).map(row)
        rows.append([4096] + (1..<10).map { Int32($0) })                   // EOA in codebook 0 at row 20
        rows += (21..<60).map(row)
        let (_, stop) = run(&s, rows: rows)
        XCTAssertEqual(stop, .endOfAudio)
        XCTAssertEqual(s.eosFrame, 20)
        XCTAssertEqual(s.generated, 21 + 10)                                // n_codebooks + 1 rows incl. the EOA row
    }

    func testSegmentLengthCapIsSilentAndBudgetIsAnError() {
        var capped = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                        lengthCap: 40, budget: 1000)
        XCTAssertEqual(run(&capped, rows: (0..<100).map(row)).stop, .lengthCap)
        XCTAssertEqual(capped.generated, 40)
        var budget = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                        lengthCap: 900, budget: 50)
        XCTAssertEqual(run(&budget, rows: (0..<100).map(row)).stop, .budget)
        XCTAssertEqual(budget.generated, 50)
    }

    func testSegmentCapCountsFromSpeechOnsetAndFlagsSpeechlessTakes() {
        // 20 silent frames (code 0..99 in codebook 0), then speech
        let silent: [[Int32]] = (0..<20).map { i in [Int32(i)] + (1..<10).map { _ in 7 } }
        let speech: [[Int32]] = (20..<200).map { i in [Int32(500 + i)] + (1..<10).map { _ in 7 } }
        var s = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096, lengthCap: 30,
                                   budget: 1000, classifier: classifier(), leadInLimit: 30)
        XCTAssertEqual(run(&s, rows: silent + speech).stop, .lengthCap)
        XCTAssertEqual(s.onsetFrame, 20)
        XCTAssertEqual(s.generated, 20 + 30)                                // cap counted from the onset
        // silent past the lead-in limit: no speech
        var quiet = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                       lengthCap: 30, budget: 1000, classifier: classifier(), leadInLimit: 15)
        XCTAssertEqual(run(&quiet, rows: silent + speech).stop, .noSpeech)
        XCTAssertNil(quiet.onsetFrame)
        // ends (EOA) without a voiced frame: no speech
        var dud = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                     lengthCap: 30, budget: 1000, classifier: classifier(), leadInLimit: 30)
        let eoa: [[Int32]] = [[4096] + (1..<10).map { _ in 7 }] + (0..<15).map { _ in [Int32(5)] + (1..<10).map { _ in 7 } }
        XCTAssertEqual(run(&dud, rows: Array(silent.prefix(5)) + eoa).stop, .noSpeech)
    }

    func testFreshSegmentStateResetsEverything() {
        let rows = (0..<80).map(row)
        func take() -> ([Int], [[Int32]]?, Int, [Float]) {
            var s = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                       lengthCap: 60, budget: 1000)
            let (chunks, _) = run(&s, rows: rows)
            let rest = s.finish()
            let decoded = chunks.reduce(0, +) + (rest?.count ?? 0)
            // the plan drops the 3 prefill frames' samples, then caps the flushed tail at the last emitted frame
            let out = s.out([Float](repeating: 1, count: decoded * 2940))
            return (chunks, rest, decoded, s.plan.flushCap([Float](repeating: 1, count: 10_000)) + out)
        }
        let a = take(), b = take()
        XCTAssertEqual(a.0, b.0)
        XCTAssertEqual(a.1, b.1)
        XCTAssertEqual(a.2, b.2)
        XCTAssertEqual(a.3.count, b.3.count)
        // 60 rows -> 51 complete generated frames + the 3 prefill frames decoded; prefill samples dropped
        XCTAssertEqual(a.2, 3 + 60 - 9)
        XCTAssertEqual(a.3.count, (60 - 9) * 2940)                          // flushCap: nothing past the last frame
        var s = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096, lengthCap: 60,
                                   budget: 1000)
        _ = run(&s, rows: rows)
        _ = s.finish()
        XCTAssertNil(s.finish(), "a finished take has nothing left to decode")
    }

    func testLeadInGateTrimsSilenceAndKeepsSpeech() {
        var g = Zonos3LeadInGate(threshold: 0.01, keep: 4)
        XCTAssertEqual(g.pass([0, 0.001, 0, 0.002, 0, 0, 0]), [])
        XCTAssertEqual(g.pass([0.001, 0, 0.5, 0.2]), [0, 0, 0.001, 0, 0.5, 0.2])     // 4 kept before the onset
        XCTAssertTrue(g.isOpen)
        XCTAssertEqual(g.pass([0, 0, 0]), [0, 0, 0])                                // open: everything passes
        var never = Zonos3LeadInGate(threshold: 0.01, keep: 4)
        XCTAssertEqual(never.pass([Float](repeating: 0.001, count: 1000)), [])
    }

    // MARK: audio helpers

    func testWAVEncoderHeaderSizesRateAndSamples() {
        let samples: [Float] = [0, 0.5, -1, 1, 2, .nan]
        let d = WAVEncoder.data(samples: samples, sampleRate: 44_100)
        func u32(_ o: Int) -> UInt32 { d[o..<(o + 4)].enumerated().reduce(0) { $0 | UInt32($1.element) << (8 * $1.offset) } }
        func u16(_ o: Int) -> UInt16 { UInt16(d[o]) | UInt16(d[o + 1]) << 8 }
        func s16(_ o: Int) -> Int16 { Int16(bitPattern: u16(o)) }
        XCTAssertEqual(d.count, 44 + 2 * samples.count)
        XCTAssertEqual(String(data: d[0..<4], encoding: .ascii), "RIFF")
        XCTAssertEqual(u32(4), UInt32(36 + 2 * samples.count))
        XCTAssertEqual(String(data: d[8..<16], encoding: .ascii), "WAVEfmt ")
        XCTAssertEqual(u32(16), 16)              // fmt chunk size
        XCTAssertEqual(u16(20), 1)               // PCM
        XCTAssertEqual(u16(22), 1)               // mono
        XCTAssertEqual(u32(24), 44_100)          // sample rate
        XCTAssertEqual(u32(28), 88_200)          // byte rate
        XCTAssertEqual(u16(32), 2)               // block align
        XCTAssertEqual(u16(34), 16)              // bits
        XCTAssertEqual(String(data: d[36..<40], encoding: .ascii), "data")
        XCTAssertEqual(u32(40), UInt32(2 * samples.count))
        XCTAssertEqual([s16(44), s16(46), s16(48), s16(50), s16(52), s16(54)], [0, 16384, -32767, 32767, 32767, 0])
    }

    func testResamplerReproducesAKnownSignal() {
        // identity (orig = new = 1): out[n] = x[n], across chunked pushes and the flush
        let W = 2
        var id = [Float](repeating: 0, count: 2 * W + 1)
        id[W] = 1
        var r = Zonos3Resampler(kernel: id, orig: 1, new: 1, width: W)
        let x = (0..<50).map { Float(sin(Double($0) * 0.3)) }
        let y = r.push(Array(x[0..<7])) + r.push(Array(x[7..<31])) + r.push(Array(x[31...])) + r.flush()
        XCTAssertEqual(y.count, x.count)
        for i in x.indices { XCTAssertEqual(y[i], x[i], accuracy: 1e-6) }
        // 2x linear interpolation (orig 1, new 2): out[2n] = x[n], out[2n+1] = (x[n] + x[n+1]) / 2
        let up: [Float] = [0, 1, 0,   0, 0.5, 0.5]
        var u = Zonos3Resampler(kernel: up, orig: 1, new: 2, width: 1)
        let ramp = (0..<20).map { Float($0) }
        let z = u.push(Array(ramp[0..<5])) + u.push(Array(ramp[5...])) + u.flush()
        XCTAssertEqual(z.count, 40)
        for i in 0..<39 { XCTAssertEqual(z[i], Float(i) / 2, accuracy: 1e-6, "sample \(i)") }
        XCTAssertEqual(z[39], 9.5, accuracy: 1e-6)                          // the last pair interpolates with 0 past the end
    }

    /// The asset's own 44160 -> 44100 kernel on a 1 kHz tone: same frequency and amplitude out.
    func testAssetResamplerKeepsAToneIntact() throws {
        guard let m = ProcessInfo.processInfo.environment["VOIXFUL_TTS_MODEL"] else {
            throw XCTSkip("set VOIXFUL_TTS_MODEL (a zonos3 .aimodel) to run the asset resampler test")
        }
        let url = URL(fileURLWithPath: m)
        let cfg = try Zonos3Config.load(modelURL: url)
        let tables = try Zonos3Tables(modelURL: url, config: cfg)
        var r = Zonos3Resampler(kernel: tables.resamplerKernel, orig: cfg.codec.resampler.orig,
                                new: cfg.codec.resampler.new, width: cfg.codec.resampler.width)
        let f = 1000.0, n = 44_160
        let x = (0..<n).map { Float(0.5 * sin(2 * .pi * f * Double($0) / 44_160)) }
        var y: [Float] = []
        for s in stride(from: 0, to: n, by: 2944) { y += r.push(Array(x[s..<min(n, s + 2944)])) }
        y += r.flush()
        XCTAssertEqual(y.count, 44_100)
        // compare the middle against the ideal 44.1 kHz tone, allowing the filter's group delay
        var best = Double.infinity
        for delay in -40...40 {
            var e = 0.0
            for i in 2000..<42_000 {
                let ideal = 0.5 * sin(2 * .pi * f * Double(i + delay) / 44_100)
                e += pow(Double(y[i]) - ideal, 2)
            }
            best = min(best, sqrt(e / 40_000))
        }
        XCTAssertLessThan(best, 0.01, "rms error vs the ideal tone")
    }

    // MARK: public API

    private struct MockSynth: Synthesizing {
        let modelName = "Mock"
        let voices = [SynthesisVoice(id: "Cillian", name: "Cillian", language: "en", style: "", gender: "male"),
                      SynthesisVoice(id: "Liesel", name: "Liesel", language: "de", style: "", gender: "female")]
        let supportedLocales = [Locale(identifier: "en-US"), Locale(identifier: "en-GB"), Locale(identifier: "de"),
                                Locale(identifier: "ja")]
        let sampleRate = 44_100.0
        func prewarm() async throws {}
        func synthesize(_ text: String, options: SynthesisOptions) -> AsyncThrowingStream<AudioChunk, Error> {
            AsyncThrowingStream { $0.finish() }
        }
        func cancel() async {}
    }

    func testVoiceSelectionAndLocaleFallback() throws {
        let t = MockSynth()
        let de = try t.selectVoice(for: SynthesisOptions(locale: Locale(identifier: "de-DE")))
        XCTAssertEqual(de, VoiceSelection(voice: t.voices[1], reason: .localeMatch))
        let ja = try t.selectVoice(for: SynthesisOptions(locale: Locale(identifier: "ja-JP")))
        XCTAssertEqual(ja, VoiceSelection(voice: t.voices[0], reason: .defaultForUnmatchedLocale))
        XCTAssertEqual(try t.selectVoice(for: SynthesisOptions()).reason, .modelDefault)
        XCTAssertEqual(try t.selectVoice(for: SynthesisOptions(voice: t.voices[1], locale: Locale(identifier: "en-US"))),
                       VoiceSelection(voice: t.voices[1], reason: .requested))
        XCTAssertThrowsError(try t.selectVoice(for: SynthesisOptions(locale: Locale(identifier: "fr-FR")))) { e in
            let s = e as? SynthesisError
            XCTAssertEqual(s?.code, .unsupportedLocale)
            XCTAssertTrue(s?.message.contains("en-US, en-GB, de, ja") ?? false, s?.message ?? "")
        }
        let ghost = SynthesisVoice(id: "Nobody", name: "Nobody", language: "en", style: "", gender: "")
        XCTAssertThrowsError(try t.selectVoice(for: SynthesisOptions(voice: ghost))) { e in
            XCTAssertEqual((e as? SynthesisError)?.code, .unknownVoice)
        }
    }

    func testOptionValidation() {
        XCTAssertNoThrow(try SynthesisOptions(temperature: 0, rate: 1).validate())
        XCTAssertNoThrow(try SynthesisOptions().validate())
        for bad in [SynthesisOptions(rate: 0), SynthesisOptions(rate: -1), SynthesisOptions(rate: .nan),
                    SynthesisOptions(rate: .infinity), SynthesisOptions(temperature: -0.1),
                    SynthesisOptions(temperature: .nan)] {
            XCTAssertThrowsError(try bad.validate()) { XCTAssertEqual(($0 as? SynthesisError)?.code, .invalidOption) }
        }
        let e = SynthesisError(.incomplete, "speech truncated")
        XCTAssertEqual(e.localizedDescription, "speech truncated")
        XCTAssertEqual(SynthesisError.Code(rawValue: "incomplete"), .incomplete)
    }

    func testEngineErrorsMapToSynthesisErrors() {
        let inc = Zonos3IncompleteError(segment: 0, segments: 2, frames: 1024, text: "x")
        XCTAssertEqual((Zonos3Synthesizer.map(inc) as? SynthesisError)?.code, .incomplete)
        XCTAssertTrue(inc.description.contains("1 of 2"))
        XCTAssertEqual((Zonos3Synthesizer.map(ASRError.invalidInput("bad")) as? SynthesisError)?.code, .invalidOption)
        XCTAssertTrue(Zonos3Synthesizer.map(CancellationError()) is CancellationError)
    }

    /// ZONOS3-specific option checks against the asset's own condition / sampling spec (sidecar only, no model load).
    func testZonos3OptionValidationAgainstAsset() throws {
        guard let m = ProcessInfo.processInfo.environment["VOIXFUL_TTS_MODEL"] else {
            throw XCTSkip("set VOIXFUL_TTS_MODEL (a zonos3 .aimodel) to run the option-validation test")
        }
        let cfg = try Zonos3Config.load(modelURL: URL(fileURLWithPath: m))
        let (defaults, none) = try Zonos3Synthesizer.resolve(options: .init(), zonos: .init(), config: cfg)
        XCTAssertEqual(defaults, Zonos3SamplingParams.upstream)
        XCTAssertNil(none)                                                      // nil rate: the model's choice
        XCTAssertEqual(try Zonos3Synthesizer.resolve(options: .init(rate: 1), zonos: .init(), config: cfg).1,
                       Zonos3Prompt.bucket(of: 14, edges: cfg.conditions.edges["speaking_rate"]!))
        XCTAssertLessThan(try Zonos3Synthesizer.resolve(options: .init(rate: 0.7), zonos: .init(), config: cfg).1!,
                          try Zonos3Synthesizer.resolve(options: .init(rate: 1.3), zonos: .init(), config: cfg).1!)
        XCTAssertEqual(try Zonos3Synthesizer.resolve(options: .init(rate: 1), zonos: .init(rateBucket: 3), config: cfg).1, 3)
        for bad in [Zonos3Options(rateBucket: 30), Zonos3Options(rateBucket: -1), Zonos3Options(topK: 0),
                    Zonos3Options(topP: 0), Zonos3Options(topP: 1.5), Zonos3Options(minP: 1),
                    Zonos3Options(repetitionPenalty: 0), Zonos3Options(repetitionCodebooks: 11),
                    Zonos3Options(maxFrames: 0)] {
            XCTAssertThrowsError(try Zonos3Synthesizer.resolve(options: .init(), zonos: bad, config: cfg), "\(bad)") {
                XCTAssertEqual(($0 as? SynthesisError)?.code, .invalidOption)
            }
        }
        // the real tokenizer: an unbroken 840-character text plans into pieces within the context limit
        let tok = try Zonos3Tokenizer(url: URL(fileURLWithPath: m).appendingPathComponent("tokenizer.json"))
        let zh = String(String(repeating: "春天来了公园里的花都开了孩子们在草地上奔跑老人们坐在长椅上聊天", count: 30).prefix(840))
        let pieces = Zonos3Text.plan(zh, maxTokens: Zonos3Engine.maxTextTokens) { tok.encodeRaw($0).count }
        XCTAssertGreaterThan(pieces.count, 3)
        XCTAssertTrue(pieces.allSatisfy { tok.encodeRaw($0).count <= Zonos3Engine.maxTextTokens })
        XCTAssertEqual(pieces.joined(), zh)
        // the stock voices come from the sidecar without loading the model
        XCTAssertEqual(try Zonos3Synthesizer.voices(modelURL: URL(fileURLWithPath: m)).count, cfg.voices.count)
    }

    // MARK: registry

    func testEveryKnownSynthesisBackendHasARegistryRow() throws {
        for b in SynthesisBackend.known { XCTAssertNotNil(SynthesisRegistry.entry(for: b), "\(b)") }
        XCTAssertNil(SynthesisRegistry.entry(for: SynthesisBackend(rawValue: "future-model")))
        XCTAssertEqual(SynthesisBackend(rawValue: "zonos3"), .zonos3)
        XCTAssertThrowsError(try SynthesisRegistry.entry(model: URL(fileURLWithPath: "/tmp/x.aimodel"),
                                                         backend: SynthesisBackend(rawValue: "future-model"))) {
            XCTAssertEqual(($0 as? SynthesisError)?.code, .unsupportedModel)
        }
    }
}
