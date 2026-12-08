// LiveFullContextTranscriber — live-microphone partials for BATCH engines.
//
// Full-context backends (Parakeet, Cohere, Granite) have no streaming decode:
// `FullContextTranscriber` buffers everything and transcribes once at
// `finalize`, which is the right shape for file transcription but shows
// nothing during a live mic session. This wrapper gives them live partials
// the way dictation apps do with batch models: re-transcribe the WHOLE
// accumulated utterance on a throttle and report each pass as a volatile
// result, then run one last pass at `finalize` for the final.
//
// Cost model: one full-clip transcribe per refresh. That's only viable
// because these engines are fast (Granite ~0.3 s, Parakeet ~0.07 s for
// clips in the smallest windows) and window-laddered — short live buffers
// hit small windows. Refreshes never overlap each other (an in-flight pass
// gates the next; audio keeps accumulating meanwhile), so a slow pass degrades
// to a lower refresh rate, never to a queue.
//
// Overlap with the FINAL pass (and with a superseding transcriber on a shared
// resident engine) is allowed at this layer: `finalize()`/`cancel()` cancel an
// abandoned refresh without awaiting it. Correctness does not depend on that
// pass having stopped — every engine runs `transcribe` under its own
// `SerialGate`, so passes on one engine execute one at a time in FIFO order,
// and a cancelled pass leaves at its next checkpoint (gate admission, after
// the encode, per decode step) without touching shared state. Awaiting the
// abandoned pass here would add nothing: the final already queues behind it
// on the gate for exactly that long.

import AVFoundation
import Foundation
import VoixfulEngine
import VoixfulSpeech

public actor LiveFullContextTranscriber<Engine: FullContextEngine>: Transcribing {

    // MARK: Transcribing / VoixfulSpeechModule
    public nonisolated let moduleIdentifier: String
    public nonisolated let modelName: String
    public nonisolated let locale: Locale
    public nonisolated let reportingOptions: ReportingOption
    public nonisolated let attributeOptions: ResultAttributeOption
    public nonisolated let results: AsyncThrowingStream<TranscriptionResult, Error>

    public static var supportedLocales: [Locale] { Engine.supportedLocales }

    private nonisolated let continuation: AsyncThrowingStream<TranscriptionResult, Error>.Continuation
    private let modelURL: URL
    private let piecesURL: URL
    private let converter = AudioInputConverter()
    private var engine: Engine?
    private var utterance: [Float] = []
    private var samplesAtLastRefresh = 0
    /// A HEAD-COMMIT pass is running. It freezes text into `committedText` and
    /// drops those samples from `utterance`, so it MUST be awaited (abandoning it
    /// would lose audio / committed text). `finalize` waits this out.
    private var commitInFlight = false
    /// A plain VOLATILE refresh pass is running. It only yields a volatile
    /// partial and mutates no committed state, so it is safe to abandon — the
    /// final pass supersedes it. `finalize` drops it immediately.
    private var refreshInFlight = false
    /// Bumped to invalidate an in-flight/unapplied plain refresh: a refresh Task
    /// applies its `yield` (and clears `refreshInFlight`) only while its captured
    /// generation still matches. `finalize` bumps it so the volatile pass it
    /// abandons can't yield after the final.
    private var refreshGeneration = 0
    /// Set by `cancel()`. Once true, `maybeRefresh` starts no NEW pass and the
    /// results stream is finished — so a cancelled live job promptly frees the
    /// shared (resident) engine for the superseding job.
    private var cancelled = false
    /// Set by `finalize()`. Stops a post-commit `maybeRefresh` (fired from
    /// `commitHead` after a head-commit that `finalize` awaited) from launching a
    /// fresh volatile pass that would race the final — the tail is about to be
    /// transcribed by the final pass anyway.
    private var finalizing = false
    /// The single in-flight detached refresh/commit pass (only one runs at a
    /// time — `refreshInFlight` gates it). Held so `cancel()` can cancel it,
    /// which trips `Task.isCancelled` inside the engine's decode loop so even the
    /// current pass bails early instead of running to completion.
    private var refreshTask: Task<Void, Never>?
    /// Transcript of audio already COMMITTED and dropped from `utterance`.
    /// Long dictation would otherwise outgrow the engine's largest window
    /// (which silently truncates) and make every refresh pass slower: once
    /// the live buffer passes `commitThreshold`, the head is split at the
    /// quietest gap, transcribed once, its text frozen here, and only the
    /// tail keeps re-transcribing — refreshes get fast again after each
    /// commit and no audio is ever dropped.
    private var committedText = ""
    /// Bumped by every head commit (which drops samples from `utterance`), so a
    /// refresh result is only ever matched against the buffer it transcribed.
    private var commitEpoch = 0
    /// The newest completed plain refresh: it transcribed `utterance[0..<samples]`
    /// in commit epoch `epoch` and produced `text` (the tail's text, without
    /// `committedText`). `finalize` reuses it instead of running another pass
    /// when nothing but silence arrived after it.
    private var lastRefresh: (samples: Int, epoch: Int, text: String)?
    /// Sample count of the in-flight plain refresh's snapshot (nil when none).
    private var inFlightSamples: Int?
    /// Woken whenever a pass (refresh or commit) finishes.
    private var passWaiters: [CheckedContinuation<Void, Never>] = []
    /// The engine reported itself warm at `prepare()` (functions loaded, a pass
    /// already done — a resident model), so no "[ preparing … ]" notice.
    private var engineWarm = false
    /// Loudest 20 ms frame (RMS) seen so far — the reference for "silence".
    private var speechLevel: Float = 0
    /// Reuse a covering refresh at finalize / refresh early on a pause.
    /// `VOIXFUL_LIVE_REUSE=0` disables both (A/B measurement).
    private let reuseEnabled = ProcessInfo.processInfo.environment["VOIXFUL_LIVE_REUSE"] != "0"

    /// New audio required before another refresh pass (16 kHz samples).
    private let refreshStride: Int
    /// Live-buffer size that triggers a head commit (16 kHz samples) — the
    /// streaming analog of `LongForm` segmentation. Clamped in `prepare()` to
    /// below the engine's fixed window so each pass stays within one window and
    /// the head is committed (never dropped) as the utterance grows past it.
    private var commitThreshold: Int

    public init(
        modelURL: URL,
        piecesURL: URL,
        locale: Locale = Locale(identifier: "en-US"),
        refreshStrideMS: Int = 700,
        commitThresholdSeconds: Int = 24
    ) {
        self.modelURL = modelURL
        self.piecesURL = piecesURL
        self.moduleIdentifier = "com.voixful.transcriber.\(Engine.identifierSuffix).live"
        self.modelName = Engine.displayName
        self.locale = locale
        self.reportingOptions = [.volatileResults]
        self.attributeOptions = []
        self.refreshStride = max(1, refreshStrideMS) * 16
        self.commitThreshold = max(8, commitThresholdSeconds) * 16_000
        let (stream, continuation) = AsyncThrowingStream<TranscriptionResult, Error>.makeStream()
        self.results = stream
        self.continuation = continuation
    }

    /// Wrap an ALREADY-loaded, prewarmed engine (residency — see
    /// `ResidentFullContextModel`). `prepare()` early-returns on a pre-set engine,
    /// so this makes the per-utterance transcriber a near no-op to spin up while
    /// reusing the shared warm model. Per-utterance buffers are fresh by virtue of
    /// being a new instance. The `piecesURL` is unused here (the engine is loaded)
    /// but kept in the signature for parity with the `modelURL:` init.
    package init(
        engine: Engine,
        piecesURL: URL,
        locale: Locale = Locale(identifier: "en-US"),
        refreshStrideMS: Int = 700,
        commitThresholdSeconds: Int = 24
    ) {
        self.modelURL = piecesURL   // unused: prepare() early-returns on the injected engine
        self.piecesURL = piecesURL
        self.moduleIdentifier = "com.voixful.transcriber.\(Engine.identifierSuffix).live"
        self.modelName = Engine.displayName
        self.locale = locale
        self.reportingOptions = [.volatileResults]
        self.attributeOptions = []
        self.refreshStride = max(1, refreshStrideMS) * 16
        // prepare() normally clamps commitThreshold to the engine's window, but it
        // early-returns on a pre-set engine — so do the clamp here from the
        // (nonisolated) window instead.
        let requested = max(8, commitThresholdSeconds) * 16_000
        let safeWindow = Int(Double(engine.maxAudioSamples) * 0.85)
        self.commitThreshold = min(requested, safeWindow)
        let (stream, continuation) = AsyncThrowingStream<TranscriptionResult, Error>.makeStream()
        self.results = stream
        self.continuation = continuation
        self.engine = engine
    }

    public func prepare() async throws {
        if let engine {
            // Injected (resident) engine: already loaded; usually already warm.
            engineWarm = await engine.isWarm
            return
        }
        let created: Engine
        do {
            created = try await Engine(modelURL: modelURL, piecesURL: piecesURL)
        } catch {
            throw VoixfulError.engine("could not load \(Engine.displayName) engine: \(error)")
        }
        engine = created

        // Commit the head BEFORE the growing buffer reaches the engine's fixed
        // window (Parakeet: 10 s): the head is transcribed and frozen, the tail
        // keeps growing — no audio is dropped and no pass exceeds one window.
        // 85% leaves headroom for a refresh stride and the split point. Clamp
        // strictly DOWN to safeWindow (never up), and never above the caller's
        // requested threshold.
        let safeWindow = Int(Double(created.maxAudioSamples) * 0.85)
        commitThreshold = min(commitThreshold, safeWindow)

        await created.prewarm()
    }

    /// True once any transcribe pass has produced a result. Until then the
    /// UI shows a warming notice — a fresh model's first pass can spend tens
    /// of seconds in one-time graph specialization, which otherwise looks
    /// like a dead session (meter moves, no words).
    private var producedFirstResult = false

    public func consume(_ input: AnalyzerInput) async throws {
        let samples = try converter.convert(input.buffer)
        utterance.append(contentsOf: samples)
        trackLevel(samples)
        maybeRefresh()
    }

    // MARK: Silence

    static var frame: Int { 320 }          // 20 ms
    static var pauseSamples: Int { 4_800 } // 300 ms: a pause long enough to refresh on

    private func trackLevel(_ samples: [Float]) {
        var i = 0
        while i + Self.frame <= samples.count {
            speechLevel = max(speechLevel, Self.rms(samples, i..<(i + Self.frame)))
            i += Self.frame
        }
    }

    static func rms(_ a: [Float], _ r: Range<Int>) -> Float {
        var e: Float = 0
        for j in r { e += a[j] * a[j] }
        return (e / Float(max(1, r.count))).squareRoot()
    }

    /// Below this frame RMS counts as silence: well under the loudest speech
    /// so far (an adaptive floor for mic gain and room noise).
    private var silenceLevel: Float { max(0.06 * speechLevel, 3e-4) }

    /// Every 20 ms frame of `utterance[range]` is silent.
    private func isSilent(_ range: Range<Int>) -> Bool {
        guard speechLevel > 0 else { return true }
        let floor = silenceLevel
        var i = range.lowerBound
        while i < range.upperBound {
            let end = min(i + Self.frame, range.upperBound)
            if Self.rms(utterance, i..<end) >= floor { return false }
            i = end
        }
        return true
    }

    /// The speaker just paused: the last 300 ms are silent and there was
    /// speech since the last refresh started. Refreshing now (rather than
    /// after a full stride) means that when the key is released during the
    /// pause, a pass covering all of the speech is already done or running.
    private var pausedAfterSpeech: Bool {
        let n = utterance.count
        guard reuseEnabled, n - samplesAtLastRefresh >= Self.pauseSamples else { return false }
        return isSilent((n - Self.pauseSamples)..<n)
            && !isSilent(samplesAtLastRefresh..<(n - Self.pauseSamples))
    }

    /// Kick a volatile re-transcribe pass if enough new audio arrived and no
    /// pass is in flight. When the live buffer has outgrown the commit
    /// threshold, this pass doubles as a head commit: transcribe up to the
    /// quietest gap, freeze that text, drop those samples. Detached so the
    /// mic feed is never blocked.
    private func maybeRefresh() {
        guard !cancelled, !finalizing, let engine, !commitInFlight, !refreshInFlight,
              utterance.count - samplesAtLastRefresh >= refreshStride || pausedAfterSpeech
        else { return }
        if !producedFirstResult && !engineWarm {
            continuation.yield(TranscriptionResult(
                text: AttributedString("[ preparing \(modelName) — first pass can take a while ]"),
                range: CMTimeRange(start: .zero, duration: .zero),
                isFinal: false))
        }
        samplesAtLastRefresh = utterance.count

        if utterance.count >= commitThreshold {
            commitInFlight = true
            let splitAt = LongForm.quietestSplit(
                utterance, from: commitThreshold / 2, to: commitThreshold)
            let head = Array(utterance[..<splitAt])
            refreshTask = Task {
                do {
                    // LongForm keeps the head safe even if it ever exceeds the
                    // window; on a transcribe error we must NOT drop the samples.
                    let text = try await LongForm.transcribe(audio: head, with: engine, locale: locale)
                    FullContextWarmth.mark(engine)
                    self.commitHead(text: text, samples: splitAt)
                } catch {
                    self.commitFailed()
                }
            }
            return
        }

        // Plain volatile refresh. Tag it with the current generation so a
        // `finalize` that bumps the generation while this pass is in flight makes
        // it drop its (about-to-be-superseded) result instead of yielding it.
        let gen = refreshGeneration
        refreshInFlight = true
        let snapshot = utterance
        let prefix = committedText
        let locale = self.locale
        let epoch = commitEpoch
        inFlightSamples = snapshot.count
        refreshTask = Task { [continuation] in
            let transcript = try? await engine.transcribe(audio: snapshot, locale: locale)
            if let transcript {
                FullContextWarmth.mark(engine)
                self.recordRefresh(samples: snapshot.count, epoch: epoch, text: transcript.text)
            }
            if gen == self.refreshGeneration, let transcript {
                let joined = LongForm.join(prefix, transcript.text)
                continuation.yield(TranscriptionResult(
                    text: AttributedString(joined),
                    range: CMTimeRange(
                        start: .zero,
                        duration: CMTime(seconds: Double(snapshot.count) / 16_000, preferredTimescale: 1_000)),
                    isFinal: false))
            }
            self.refreshDone(gen: gen)
        }
    }

    /// A plain refresh Task finished. Only clear `refreshInFlight` if this pass is
    /// still current — a `finalize` that abandoned it already cleared the flag and
    /// moved the generation on, and clearing it here for a stale pass is a no-op
    /// we skip to keep the intent explicit.
    private func refreshDone(gen: Int) {
        producedFirstResult = true
        defer { wakePassWaiters() }
        guard gen == refreshGeneration else { return }
        refreshInFlight = false
        inFlightSamples = nil
    }

    private func recordRefresh(samples: Int, epoch: Int, text: String) {
        guard epoch == commitEpoch, samples >= (lastRefresh?.samples ?? 0) || lastRefresh?.epoch != epoch
        else { return }
        lastRefresh = (samples, epoch, text)
    }

    private func wakePassWaiters() {
        let waiters = passWaiters
        passWaiters = []
        for w in waiters { w.resume() }
    }

    /// Suspend until the next pass (refresh or commit) finishes.
    private func waitForPass() async {
        await withCheckedContinuation { passWaiters.append($0) }
    }

    /// A completed refresh that covers everything `finalize` would transcribe:
    /// same commit epoch, one pass (fits a LongForm chunk), and nothing but
    /// silence after it. Its text IS the final pass's text up to trailing
    /// silence, so finalize can skip the pass.
    private func reusableRefresh(engine: Engine) -> String? {
        guard reuseEnabled, let last = lastRefresh, last.epoch == commitEpoch,
              last.samples <= utterance.count,
              utterance.count <= Int(Double(engine.maxAudioSamples) * LongForm.fillFraction)
        else { return nil }
        if last.samples == utterance.count || isSilent(last.samples..<utterance.count) {
            return last.text
        }
        return nil
    }

    private func commitHead(text: String, samples: Int) {
        // A completed commit means the model is warm — stop re-showing the
        // "[ preparing… ]" banner in a commit-dominated session (large models /
        // long dictation, where plain refreshes may never land between commits).
        producedFirstResult = true
        committedText = LongForm.join(committedText, text)
        utterance.removeFirst(min(samples, utterance.count))
        samplesAtLastRefresh = 0
        commitEpoch &+= 1
        lastRefresh = nil
        commitInFlight = false
        wakePassWaiters()
        maybeRefresh()  // tail may already be past the refresh stride
    }

    /// A head-commit transcribe failed (e.g. transient specialization/OOM).
    /// Keep the head samples in `utterance` so the next pass retries — a failed
    /// commit must never silently drop audio. Reset the refresh accounting so
    /// the retry fires without waiting a whole extra stride.
    private func commitFailed() {
        commitInFlight = false
        samplesAtLastRefresh = 0
        wakePassWaiters()
    }

    public func finalize() async throws {
        // Re-entry, or finalize-after-cancel: an in-flight finalize (or cancel())
        // already owns the terminal. Return WITHOUT finishing — a second call must
        // not cut off the first finalize's `isFinal`, nor (in the resident/
        // supersede path) run a second heavy `LongForm.transcribe` that re-occupies
        // the shared engine and delays a superseding job. cancel() already
        // finished the stream, so there's nothing left to do.
        guard !finalizing, !cancelled else { return }
        guard let engine else { continuation.finish(); return }
        do {
            finalizing = true
            // Wait out an in-flight HEAD COMMIT first so the tail buffer and
            // committedText are settled before the final (it is not
            // abandonable: it mutates committedText/utterance).
            while commitInFlight { await waitForPass() }
            // An in-flight plain refresh whose snapshot already covers
            // everything but silence will produce exactly the final's text:
            // let it finish (its result is reused below) instead of cancelling
            // it and running the same pass again.
            if reuseEnabled, refreshInFlight, let n = inFlightSamples, n <= utterance.count,
               n == utterance.count || isSilent(n..<utterance.count) {
                while refreshInFlight { await waitForPass() }
            }
            // Any other plain refresh is about to be superseded by the final
            // pass, so don't wait it out: bump the generation (its result, if
            // it ever lands, is stale and won't yield), drop our in-flight flag
            // and cancel the detached pass so it stops at its next checkpoint
            // and frees the engine for the final sooner (the final then waits
            // on the engine's gate only until that pass leaves — never runs
            // alongside it).
            refreshGeneration &+= 1
            refreshInFlight = false
            inFlightSamples = nil
            refreshTask?.cancel()
            // Segment defensively: the tail is normally below the window after
            // commits, but a final burst with no pause could push it over.
            let tail: String
            if let reused = reusableRefresh(engine: engine) {
                tail = reused
            } else {
                tail = try await LongForm.transcribe(audio: utterance, with: engine, locale: locale)
            }
            let full = LongForm.join(committedText, tail)
            let duration = Double(utterance.count) / 16_000.0
            continuation.yield(TranscriptionResult(
                text: AttributedString(full),
                range: CMTimeRange(
                    start: .zero,
                    duration: CMTime(seconds: duration, preferredTimescale: 1_000)),
                isFinal: true))
            continuation.finish()
        } catch {
            let wrapped = VoixfulError.engine("finalize failed: \(error)")
            continuation.finish(throwing: wrapped)
            throw wrapped
        }
    }

    /// Prompt, cooperative cancel. Sets the stop flag so no NEW refresh pass is
    /// started, cancels the single in-flight detached pass (it leaves at the
    /// engine's next cancellation checkpoint — gate admission, after the
    /// encode, or the next decode step), and finishes the results stream —
    /// WITHOUT awaiting the in-flight pass. The next job on a shared (resident)
    /// engine queues behind that draining pass on the engine's `SerialGate`, so
    /// it can never interleave with it; no final result is emitted for the
    /// cancelled job.
    public func cancel() async {
        cancelled = true
        refreshTask?.cancel()
        refreshTask = nil
        continuation.finish()
    }
}
