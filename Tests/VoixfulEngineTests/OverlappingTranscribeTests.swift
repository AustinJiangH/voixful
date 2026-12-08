// Overlapping `transcribe` calls on ONE engine — no real model. The live
// transcriber legitimately issues overlapping calls (finalize()/cancel()
// abandon a refresh without awaiting it; a resident model vends the next
// transcriber while the old pass drains). What must hold is that the engine's
// GATED BODY never runs concurrently, and that per-call actor state survives.
//
// `ProbeEngine` is shaped like ParakeetTDTEngine: it resets + "seeds" state on
// the actor, suspends in a non-cancellable "encode" (a detached sleep, like a
// Core AI dispatch that ignores cancellation), then checks the seed before
// "decoding". If two bodies interleave, the seed is applied twice — exactly
// the double blank-seed that cost Parakeet its sentence heads.

import AVFoundation
import XCTest
import VoixfulEngine
import VoixfulFullContext
@testable import VoixfulSpeech

private final class ProbeStats: @unchecked Sendable {
    private let lock = NSLock()
    private var _calls = 0, _maxCalls = 0
    private var _bodies = 0, _maxBodies = 0
    private var _corrupted = 0, _bodiesRun = 0

    var maxCalls: Int { lock.lock(); defer { lock.unlock() }; return _maxCalls }
    var maxBodies: Int { lock.lock(); defer { lock.unlock() }; return _maxBodies }
    var bodiesInFlight: Int { lock.lock(); defer { lock.unlock() }; return _bodies }
    var corrupted: Int { lock.lock(); defer { lock.unlock() }; return _corrupted }
    var bodiesRun: Int { lock.lock(); defer { lock.unlock() }; return _bodiesRun }

    func callEnter() { lock.lock(); _calls += 1; _maxCalls = max(_maxCalls, _calls); lock.unlock() }
    func callExit() { lock.lock(); _calls -= 1; lock.unlock() }
    func bodyEnter() {
        lock.lock(); _bodies += 1; _bodiesRun += 1; _maxBodies = max(_maxBodies, _bodies); lock.unlock()
    }
    func bodyExit() { lock.lock(); _bodies -= 1; lock.unlock() }
    func corrupt() { lock.lock(); _corrupted += 1; lock.unlock() }
    func reset() {
        lock.lock()
        _calls = 0; _maxCalls = 0; _bodies = 0; _maxBodies = 0; _corrupted = 0; _bodiesRun = 0
        lock.unlock()
    }
}

/// Global: the resident path constructs the engine via `init(modelURL:piecesURL:)`.
private let probe = ProbeStats()

private actor ProbeEngine: FullContextEngine {
    static let displayName = "Probe"
    static let identifierSuffix = "probe"
    static var supportedLocales: [Locale] { [Locale(identifier: "en-US")] }
    nonisolated let maxAudioSamples = 160_000   // 10 s: test buffers stay one plain pass

    private let transcribeGate = SerialGate()
    /// Per-call state on the actor, like Parakeet's prediction network.
    private var seeds = 0

    init(modelURL: URL, piecesURL: URL) async throws {}
    func prewarm() {}

    func transcribe(audio: [Float]) async throws -> Transcript {
        probe.callEnter()
        defer { probe.callExit() }
        return try await transcribeGate.withLock { try await transcribeLocked(audio: audio) }
    }

    private func transcribeLocked(audio: [Float]) async throws -> Transcript {
        probe.bodyEnter()
        defer { probe.bodyExit() }
        seeds = 0                                  // reset …
        await Task.yield()
        seeds += 1                                 // … + seed step
        await Self.uncancellableWork(ms: 15)       // "mel + encode"
        try Task.checkCancellation()               // after-encode checkpoint
        if seeds != 1 { probe.corrupt() }          // another body re-seeded us
        var words: [String] = []
        var prev: Float = 0
        for v in audio {                           // "decode"
            if v != 0, v != prev { words.append("w\(Int(v))") }
            prev = v
        }
        return Transcript(text: words.joined(separator: " "), segments: [], language: nil)
    }

    /// Simulates a Core AI dispatch: runs to completion even if cancelled.
    private static func uncancellableWork(ms: Int) async {
        await Task.detached { try? await Task.sleep(for: .milliseconds(ms)) }.value
    }
}

final class OverlappingTranscribeTests: XCTestCase {

    private let nul = URL(fileURLWithPath: "/dev/null")

    private func input(_ audio: [Float]) -> AnalyzerInput {
        let fmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000,
                                channels: 1, interleaved: false)!
        let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(audio.count))!
        buf.frameLength = AVAudioFrameCount(audio.count)
        audio.withUnsafeBufferPointer { src in
            buf.floatChannelData![0].update(from: src.baseAddress!, count: audio.count)
        }
        return AnalyzerInput(buffer: buf)
    }

    /// Two "words": 0.5 s of 3, 0.25 s silence, 0.5 s of 4 → "w3 w4".
    private var clip: [Float] {
        [Float](repeating: 3, count: 8_000) + [Float](repeating: 0, count: 4_000)
            + [Float](repeating: 4, count: 8_000)
    }

    private func finalText(of t: any Transcribing) -> Task<String?, Never> {
        let stream = t.results
        return Task {
            var final: String?
            do { for try await r in stream where r.isFinal { final = String(r.text.characters) } } catch {}
            return final
        }
    }

    private func poll(_ timeout: Duration = .seconds(5), until: @Sendable () -> Bool) async {
        let clock = ContinuousClock()
        let deadline = clock.now.advanced(by: timeout)
        while clock.now < deadline {
            if until() { return }
            try? await Task.sleep(for: .milliseconds(2))
        }
    }

    // One buffer, then finalize() immediately (the downstream app's repro):
    // consume launches a refresh, finalize cancels it without awaiting and runs
    // the final — overlapping CALLS, but never overlapping bodies.
    func testFinalizeRightAfterConsumeNeverOverlapsBodies() async throws {
        probe.reset()
        let engine = try await ProbeEngine(modelURL: nul, piecesURL: nul)
        for _ in 0..<20 {
            let live = LiveFullContextTranscriber<ProbeEngine>(
                engine: engine, piecesURL: nul, refreshStrideMS: 300)
            try await live.prepare()
            let final = finalText(of: live)
            try await live.consume(input(clip))
            // The mic tail: more speech after the refresh launched, so the
            // final pass cannot reuse it and must overlap it.
            try await live.consume(input([Float](repeating: 4, count: 320)))
            try await live.finalize()
            let text = await final.value
            XCTAssertEqual(text, "w3 w4")
        }
        await poll { probe.bodiesInFlight == 0 }
        XCTAssertGreaterThanOrEqual(probe.maxCalls, 2,
            "scenario must actually overlap transcribe calls, or it proves nothing")
        XCTAssertEqual(probe.maxBodies, 1, "two gated bodies ran concurrently")
        XCTAssertEqual(probe.corrupted, 0, "per-call actor state was reset/advanced mid-pass")
    }

    // A refresh that is already INSIDE the body (mid-"encode") when finalize
    // cancels it: the final must wait for it at the gate, and the cancelled pass
    // must leave at its after-encode checkpoint rather than decode.
    func testFinalizeDuringInFlightRefreshBody() async throws {
        probe.reset()
        let engine = try await ProbeEngine(modelURL: nul, piecesURL: nul)
        let live = LiveFullContextTranscriber<ProbeEngine>(
            engine: engine, piecesURL: nul, refreshStrideMS: 300)
        try await live.prepare()
        let final = finalText(of: live)
        try await live.consume(input(clip))
        await poll { probe.bodiesInFlight == 1 }
        XCTAssertEqual(probe.bodiesInFlight, 1, "refresh body should be in flight")
        try await live.finalize()
        let text = await final.value
        XCTAssertEqual(text, "w3 w4")
        XCTAssertEqual(probe.maxBodies, 1)
        XCTAssertEqual(probe.corrupted, 0)
    }

    // cancel() mid-pass, then a NEW transcriber on the same engine runs at once
    // (cancel() does not await the draining pass).
    func testCancelThenNextTranscriberOnSharedEngine() async throws {
        probe.reset()
        let engine = try await ProbeEngine(modelURL: nul, piecesURL: nul)
        for _ in 0..<10 {
            let old = LiveFullContextTranscriber<ProbeEngine>(
                engine: engine, piecesURL: nul, refreshStrideMS: 300)
            try await old.prepare()
            try await old.consume(input(clip))
            await poll { probe.bodiesInFlight == 1 }
            await old.cancel()

            let next = LiveFullContextTranscriber<ProbeEngine>(
                engine: engine, piecesURL: nul, refreshStrideMS: 300)
            try await next.prepare()
            let final = finalText(of: next)
            try await next.consume(input(clip))
            try await next.finalize()
            let text = await final.value
            XCTAssertEqual(text, "w3 w4")
        }
        await poll { probe.bodiesInFlight == 0 }
        XCTAssertGreaterThanOrEqual(probe.maxCalls, 2)
        XCTAssertEqual(probe.maxBodies, 1)
        XCTAssertEqual(probe.corrupted, 0)
    }

    // Resident model: vending a second transcriber supersedes (cancels) the
    // first while its pass is still draining on the shared engine.
    func testResidentSupersedeWhilePassDrains() async throws {
        probe.reset()
        let model = ResidentFullContextModel<ProbeEngine>(
            modelURL: nul, piecesURL: nul, refreshStrideMS: 300,
            offload: .pinned, clock: ContinuousClock())
        for _ in 0..<5 {
            let first = try await model.transcriber(locale: nil)
            try await first.prepare()
            try await first.consume(input(clip))
            await poll { probe.bodiesInFlight == 1 }

            let second = try await model.transcriber(locale: nil)   // cancels `first`
            try await second.prepare()
            let final = finalText(of: second)
            try await second.consume(input(clip))
            try await second.finalize()
            let text = await final.value
            XCTAssertEqual(text, "w3 w4")
        }
        await poll { probe.bodiesInFlight == 0 }
        XCTAssertGreaterThanOrEqual(probe.maxCalls, 2)
        XCTAssertEqual(probe.maxBodies, 1)
        XCTAssertEqual(probe.corrupted, 0)
        await model.unload()
    }
}
