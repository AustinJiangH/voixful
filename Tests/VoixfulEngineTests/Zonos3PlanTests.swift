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

    /// Second-review cases: inner-period words are abbreviations only when every part is 1–2 letters, ordinary words
    /// are not abbreviations, and a word with a capital inside starts a sentence.
    func testSentencesDoNotOverMerge() {
        XCTAssertEqual(Zonos3Text.sentences("Email me at a.b@c.org. Done."), ["Email me at a.b@c.org.", "Done."])
        XCTAssertEqual(Zonos3Text.sentences("Version 2.0 shipped. iPhone sales rose."),
                       ["Version 2.0 shipped.", "iPhone sales rose."])
        XCTAssertEqual(Zonos3Text.sentences("Fuimos al mar. Luego comimos."), ["Fuimos al mar.", "Luego comimos."])
        XCTAssertEqual(Zonos3Text.sentences("Il est. Oui."), ["Il est.", "Oui."])
        XCTAssertEqual(Zonos3Text.sentences("We shipped 2.0. Then it broke."), ["We shipped 2.0.", "Then it broke."])
        XCTAssertEqual(Zonos3Text.sentences("Il en a sept. Moi aussi."), ["Il en a sept.", "Moi aussi."])
        XCTAssertEqual(Zonos3Text.sentences("Vimos un ave. Era azul."), ["Vimos un ave.", "Era azul."])
        // still abbreviations: short-part inner periods, and number-only ones before a number
        XCTAssertEqual(Zonos3Text.sentences("She has a Ph.D. In physics too."), ["She has a Ph.D. In physics too."])
        XCTAssertEqual(Zonos3Text.sentences("Wir kommen z.B. Morgen. Gut."), ["Wir kommen z.B. Morgen.", "Gut."])
        XCTAssertEqual(Zonos3Text.sentences("It opened on Mar. 5 in Rome. Good."), ["It opened on Mar. 5 in Rome.", "Good."])
        XCTAssertEqual(Zonos3Text.sentences("Pi is about 3.14159. Close enough."), ["Pi is about 3.14159.", "Close enough."])
        // no text is lost by any split
        for t in ["Email me at a.b@c.org. Done.", "Version 2.0 shipped. iPhone sales rose."] {
            XCTAssertEqual(Zonos3Text.sentences(t).joined(separator: " "), t)
        }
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

    func testUnspeakablePiecesMergeAndAreDetected() {
        let tokens: (String) -> Int = { $0.split(separator: " ").count }
        XCTAssertFalse(Zonos3Text.hasSpeakableContent("…"))
        XCTAssertFalse(Zonos3Text.hasSpeakableContent(" ?! -- … ** "))
        XCTAssertTrue(Zonos3Text.hasSpeakableContent("… 5"))
        XCTAssertTrue(Zonos3Text.hasSpeakableContent("好。"))
        let dashes = "-- -- -- -- -- -- !!!"
        XCTAssertEqual(Zonos3Text.plan("The library opens at nine. \(dashes) Most visitors read there.",
                                       maxTokens: 160, tokens: tokens),
                       ["The library opens at nine.", "\(dashes) Most visitors read there."])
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

    func testSegmentResetRestoresTheFreshState() {
        // 20 silent frames, speech, an EOA at row 50: dirties rows, onset, EOS, countdown, classifier and plan
        var rows: [[Int32]] = (0..<20).map { i in [Int32(i)] + (1..<10).map { _ in 7 } }
        rows += (20..<50).map { i in [Int32(500 + i)] + (1..<10).map { _ in 7 } }
        rows.append([4096] + (1..<10).map { _ in 7 })
        rows += (0..<12).map { _ in [Int32(900)] + (1..<10).map { _ in 7 } }
        let fresh = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                       lengthCap: 500, budget: 1000, classifier: classifier(), leadInLimit: 30)
        var s = fresh
        let first = run(&s, rows: rows)
        XCTAssertEqual(first.stop, .endOfAudio)
        XCTAssertEqual(s.onsetFrame, 20)
        XCTAssertEqual(s.eosFrame, 50)
        let firstRest = s.finish()
        XCTAssertNotEqual(s, fresh, "the take changed the state")
        s.reset()
        XCTAssertEqual(s, fresh, "reset restores every field, the decode plan included")
        XCTAssertNil(s.onsetFrame)
        XCTAssertNil(s.eosFrame)
        XCTAssertEqual(s.generated, 0)
        // and a take after the reset behaves exactly like the first one
        let second = run(&s, rows: rows)
        XCTAssertEqual(second.chunks, first.chunks)
        XCTAssertEqual(second.stop, first.stop)
        XCTAssertEqual(s.finish(), firstRest)
        XCTAssertNil(s.finish(), "a finished take has nothing left to decode")
    }

    /// The length cap / budget must not cut the post-EOS countdown: every frame up to the EOS is decoded.
    func testCountdownFinishesBeforeTheCapOrBudgetApplies() {
        var rows = (0..<20).map(row)
        rows.append([4096] + (1..<10).map { Int32($0) })                   // EOA at row 20 -> frame 20
        rows += (21..<60).map(row)
        for (cap, budget) in [(25, 1000), (1000, 25), (21, 21)] {
            var s = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                       lengthCap: cap, budget: budget)
            let (chunks, stop) = run(&s, rows: rows)
            XCTAssertEqual(stop, .endOfAudio, "cap \(cap) budget \(budget)")
            XCTAssertEqual(s.generated, 21 + 10, "the whole 11-row countdown ran")
            let decoded = chunks.reduce(0, +) + (s.finish()?.count ?? 0)
            XCTAssertEqual(decoded, 3 + 20, "prefill + every generated frame before the EOS")
        }
        // without an EOS the cap still stops at the cap
        var capped = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                        lengthCap: 25, budget: 1000)
        XCTAssertEqual(run(&capped, rows: (0..<60).map(row)).stop, .lengthCap)
        XCTAssertEqual(capped.generated, 25)
    }

    // MARK: takes (retry / hold) through the runner, with injected rows

    /// Rows for a scripted take: `silent` silent frames, then `speech` voiced ones, then (if `eoa`) an EOA row and
    /// its tail; codebook 0 carries the classifier's signal.
    private func script(silent: Int, speech: Int, eoa: Bool) -> [[Int32]] {
        var r: [[Int32]] = (0..<silent).map { i in [Int32(i % 100)] + (1..<10).map { _ in 7 } }
        r += (0..<speech).map { i in [Int32(500 + i)] + (1..<10).map { _ in 7 } }
        if eoa { r.append([4096] + (1..<10).map { _ in 7 }) }
        r += (0..<40).map { _ in [Int32(900)] + (1..<10).map { _ in 7 } }
        return r
    }

    private struct TakeRun {
        var outcome: Zonos3SegmentRunner.Outcome
        var begun: [Int]
        var emitted: [Float]
        var rowsAtFirstEmit: [Int: Int]       // attempt -> rows pushed when its first audio was emitted
    }

    /// Run the segment runner over scripted takes; each take's decoded audio is a constant marking its attempt
    /// (0.9 + 0.01 × attempt), loud enough to open the amplitude gate at once.
    private func runTakes(_ takes: [[[Int32]]], leadIn: Int = 30, cap: Int = 200) async throws -> TakeRun {
        let seg = Zonos3SegmentState(prefillRows: prefill(), plan: plan(), nCodebooks: 10, eoaID: 4096,
                                     lengthCap: cap, budget: 1000, classifier: classifier(), leadInLimit: leadIn)
        var attempt = -1, index = 0
        var begun: [Int] = [], emitted: [Float] = [], firstEmit: [Int: Int] = [:]
        let outcome = try await Zonos3SegmentRunner.run(
            segment: seg, maxRetries: 2, trimLeadIn: true,
            begin: { a in attempt = a; index = 0; begun.append(a) },
            nextRow: { defer { index += 1 }; return takes[attempt][index] },
            advance: { _ in },
            decode: { frames in [Float](repeating: 0.9 + 0.01 * Float(attempt), count: frames.count * 2940) },
            flush: { [Float](repeating: 0.9 + 0.01 * Float(attempt), count: 1000) },
            emit: { pcm in
                if firstEmit[attempt] == nil { firstEmit[attempt] = index }
                emitted += pcm
            })
        return TakeRun(outcome: outcome, begun: begun, emitted: emitted, rowsAtFirstEmit: firstEmit)
    }

    func testRunnerRetriesASpeechlessTakeAndPlaysOnlyTheAcceptedOne() async throws {
        // take 0: silent past the lead-in limit (its decoded audio is loud noise); take 1: speech after 20 silent
        // frames, then end-of-audio
        let r = try await runTakes([script(silent: 60, speech: 0, eoa: false), script(silent: 20, speech: 30, eoa: true)])
        XCTAssertEqual(r.begun, [0, 1])
        XCTAssertEqual(r.outcome.takes.map(\.stop), [.noSpeech, .endOfAudio])
        XCTAssertEqual(r.outcome.takes[1].onsetFrame, 20)
        XCTAssertFalse(r.emitted.isEmpty)
        XCTAssertTrue(r.emitted.allSatisfy { abs($0 - 0.91) < 1e-6 }, "only the accepted take is audible")
        XCTAssertNil(r.rowsAtFirstEmit[0], "the rejected take emitted nothing")
        // held until the onset frame (20) was classified: frame 20 is complete once row 29 is generated
        XCTAssertGreaterThanOrEqual(r.rowsAtFirstEmit[1] ?? 0, 30)
    }

    func testRunnerRejectsEveryTakeWithoutEmitting() async throws {
        let quiet = script(silent: 60, speech: 0, eoa: false)
        let endsSilent = script(silent: 8, speech: 0, eoa: true)
        let r = try await runTakes([quiet, endsSilent, quiet])
        XCTAssertEqual(r.begun, [0, 1, 2], "maxRetries 2: three takes")
        XCTAssertEqual(r.outcome.stop, .noSpeech)
        XCTAssertEqual(r.outcome.takes.map(\.stop), [.noSpeech, .noSpeech, .noSpeech])
        XCTAssertTrue(r.emitted.isEmpty, "no rejected take is ever audible")
    }

    func testRunnerAcceptsTheFirstTakeWithSpeech() async throws {
        let r = try await runTakes([script(silent: 2, speech: 40, eoa: true), script(silent: 60, speech: 0, eoa: false)])
        XCTAssertEqual(r.begun, [0])
        XCTAssertEqual(r.outcome.takes.map(\.stop), [.endOfAudio])
        // everything decoded for the take comes out: (prefill dropped) 42 frames before the EOS + the capped flush
        XCTAssertEqual(r.emitted.count, 42 * 2940)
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

    func testRateOneMapsToTheMiddleBucket() {
        // 29 quantile edges -> 30 buckets; rate 1.0 = the median edge -> bucket 15, the upper middle bucket
        let edges: [Double] = (0..<29).map { 6.5 + Double($0) * 0.8 }
        XCTAssertEqual(Zonos3Synthesizer.typicalBytesPerSecond(edges: edges), edges[14])
        XCTAssertEqual(Zonos3Synthesizer.rateBucket(for: 1, edges: edges), 15)
        XCTAssertLessThan(Zonos3Synthesizer.rateBucket(for: 0.8, edges: edges), 15)
        XCTAssertGreaterThan(Zonos3Synthesizer.rateBucket(for: 1.25, edges: edges), 15)
        XCTAssertEqual(Zonos3Synthesizer.rateBucket(for: 0.01, edges: edges), 0)
        XCTAssertEqual(Zonos3Synthesizer.rateBucket(for: 100, edges: edges), 29)
        // options are usable as dictionary keys
        let a = SynthesisOptions(seed: 1, rate: 1), b = SynthesisOptions(seed: 1, rate: 1)
        XCTAssertEqual(Set([a, b]).count, 1)
    }

    /// An asset converted before the silence classifier was bundled is refused at load with a clear message.
    func testAssetWithoutSilenceClassifierIsRefused() throws {
        var cfg: [String: Any] = [
            "format": 1, "sample_rate": 44100, "hop": 2940, "n_codebooks": 10, "audio_vocab": 4098,
            "codebook_size": 4096, "eoa_id": 4096, "audio_pad_id": 4097, "text_pad_id": 8196,
            "text": ["bos": 2, "eos": 3, "offset": 4, "tokenizer": "tokenizer.json"],
            "dim": 1024, "max_seq": 1536, "max_frames": 1024, "prefill_blocks": [32, 8],
            "decode_buckets": [15, 8, 4, 2, 1], "mask_neg": -30000.0, "rope_theta": 10000.0,
            "state": ["conv": [9, 1536, 3], "gdn": [9, 4, 128, 128], "kv": [2, 1536, 4, 32]], "lm_dtype": "fp16",
            "embeddings": ["file": "embeddings.bin", "dtype": "bfloat16", "tables": [] as [Any]],
            "voices_file": "voices.bin",
            "voices": [["name": "Wyatt", "language": "en", "style": "American", "gender": "male", "group": "English"]],
            "conditions": ["names": ["speaking_rate"], "bucket_counts": [30], "edges": ["speaking_rate": [6.5]]],
            "silence_frame": Self.silence, "silence_prefill_frames": 3,
            "sampling": ["temperature": 0.75, "topk": 80, "top_p": 0.69, "min_p": 0.0, "repetition_penalty": 2.4,
                         "repetition_window": 96, "repetition_codebooks": 6],
            "codec": ["file": "codec.bin", "n_ffts": [736, 2208], "head_hop": 184, "max_log_magnitude": 4.6,
                      "mixer_taps": 127, "resampler": ["orig": 736, "new": 441, "width": 6, "kernel": [441, 16]],
                      "head_frames_per_code": 16, "sem_hist": [1], "head_hist": [1], "kv": [] as [Any],
                      "headroom_db": 3.0, "output_limit_dbfs": -1.0, "stream_first_chunk": 1, "stream_chunk": 15],
            "languages": [["code": "en_us", "label": "US English", "speech": "en"]],
        ]
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("zonos3-old-\(UUID().uuidString).aimodel")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func write() throws {
            try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("zonos3.json"))
        }
        try write()
        XCTAssertThrowsError(try Zonos3Config.load(modelURL: dir)) { e in
            XCTAssertTrue(e is Zonos3OutdatedAssetError, "\(e)")
            XCTAssertTrue("\(e)".contains("predates the silence classifier; re-convert with convert/zonos3-mini"), "\(e)")
        }
        XCTAssertThrowsError(try Zonos3Synthesizer.voices(modelURL: dir)) { e in
            XCTAssertEqual((e as? SynthesisError)?.code, .unsupportedModel)
        }
        // the same sidecar with the classifier loads
        cfg["silence_classifier"] = ["file": "silence.bin", "n_codebooks": 10, "codebook_size": 4096, "threshold": 102]
        try write()
        XCTAssertEqual(try Zonos3Config.load(modelURL: dir).silenceClassifier?.threshold, 102)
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
        let dud = Zonos3NoSpeechError(segment: 1, segments: 3, takes: 3, text: "Okay then.")
        let mapped = Zonos3Synthesizer.map(dud) as? SynthesisError
        XCTAssertEqual(mapped?.code, .noSpeech)
        XCTAssertTrue(mapped?.message.contains("\"Okay then.\"") ?? false, mapped?.message ?? "")
        XCTAssertTrue(Zonos3NoSpeechError(segment: 0, segments: 1, takes: 0, text: "…").description
            .contains("no letters or digits"))
        XCTAssertEqual((Zonos3Synthesizer.map(Zonos3OutdatedAssetError(message: "old")) as? SynthesisError)?.code,
                       .unsupportedModel)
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
        let rateBuckets = cfg.conditions.bucketCounts[cfg.conditions.names.firstIndex(of: "speaking_rate")!]
        XCTAssertEqual(try Zonos3Synthesizer.resolve(options: .init(rate: 1), zonos: .init(), config: cfg).1,
                       rateBuckets / 2)                                         // rate 1.0: the middle bucket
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
