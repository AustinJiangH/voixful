// One generation's bookkeeping, kept apart from the engine so the stop logic and the per-segment reset are
// unit-testable without an asset.

import Foundation

/// One generation's row bookkeeping (a fresh value per text segment and per take, so nothing carries over): the
/// delayed-row buffer, EOS detection + the n_codebooks + 1 row countdown after it, speech onset (upstream's silence
/// classifier), the frame limits and the streaming decode plan. The engine feeds it sampled rows; it says what to
/// decode and when, and why the generation stopped.
public struct Zonos3SegmentState: Sendable, Equatable {
    public enum Stop: Sendable, Equatable {
        /// The model ended the take (EOA seen, its tail generated) after speaking.
        case endOfAudio
        /// The length cap ran out first: a run-on, cut. Normal and silent.
        case lengthCap
        /// The context / max-frame budget ran out before end-of-audio: the take is truncated (an error).
        case budget
        /// No speech: the take stayed silent for the whole lead-in limit, or ended without a voiced frame.
        /// The engine regenerates it with another seed.
        case noSpeech
    }

    public let nCodebooks: Int
    public let eoaID: Int32
    public let prefill: Int
    /// Generated rows the length cap allows, counted from speech onset (from the first row without a classifier).
    /// Not applied while the post-EOS countdown runs (the tail rows complete frames before the EOS).
    public let lengthCap: Int
    /// Generated rows the frame budget allows before end-of-audio. Like the cap, not applied during the countdown,
    /// so a caller bounded by the context must leave n_codebooks + 1 rows of room past it.
    public let budget: Int
    /// Silent generated frames allowed before speech starts (with a classifier).
    public let leadInLimit: Int
    /// Nil only for teacher-forced debug runs (`ZONOS3_FORCE_ROWS`): no onset detection, the cap counts from row 0.
    public let classifier: Zonos3SilenceClassifier?
    private let initialPlan: Zonos3StreamPlan
    private let prefillRows: [[Int32]]
    public private(set) var plan: Zonos3StreamPlan
    public private(set) var buffer: [[Int32]]
    public private(set) var generated = 0
    /// Generated frame (0 = first generated frame) of the EOS, once seen.
    public private(set) var eosFrame: Int? = nil
    /// Generated frame where speech starts: the first complete frame the classifier calls voiced.
    public private(set) var onsetFrame: Int? = nil
    private var classified = 0
    private var countdown = -1

    public init(prefillRows: [[Int32]], plan: Zonos3StreamPlan, nCodebooks: Int, eoaID: Int32, lengthCap: Int,
                budget: Int, classifier: Zonos3SilenceClassifier? = nil, leadInLimit: Int = 30) {
        self.nCodebooks = nCodebooks
        self.eoaID = eoaID
        self.prefill = prefillRows.count
        self.lengthCap = max(1, lengthCap)
        self.budget = max(1, budget)
        self.classifier = classifier
        self.leadInLimit = max(1, leadInLimit)
        self.initialPlan = plan
        self.plan = plan
        self.prefillRows = prefillRows.map { Array($0.prefix(nCodebooks)) }
        self.buffer = self.prefillRows
    }

    /// Back to the state before the first `push` (a new take of the same segment): rows, EOS, onset, countdown and
    /// the decode plan all start over.
    public mutating func reset() {
        plan = initialPlan
        buffer = prefillRows
        generated = 0
        eosFrame = nil
        onsetFrame = nil
        classified = 0
        countdown = -1
    }

    /// Speech has been found (or there is no classifier to look for it): audio decoded so far may be played.
    public var hasSpeech: Bool { classifier == nil || onsetFrame != nil }

    /// Record one generated row; returns the frames to decode now (nil if none) and the stop reason once the
    /// generation is over (then call `finish` for the remaining frames instead of decoding a chunk).
    public mutating func push(_ codes: [Int32]) -> (chunk: [[Int32]]?, stop: Stop?) {
        let index = generated
        generated += 1
        buffer.append(codes)
        if eosFrame == nil, let maxCol = codes.indices.filter({ codes[$0] == eoaID }).max() {
            eosFrame = max(0, index - maxCol)
            countdown = nCodebooks + 1
        }
        classifyCompleteFrames()
        var stop: Stop? = nil
        if countdown > 0 {
            // After the EOS: the tail rows complete the frames before it, so neither the cap nor the budget cuts
            // the countdown short (that would drop up to n_codebooks − 1 undecoded frames of an ended take).
            countdown -= 1
            if countdown == 0 { stop = (classifier != nil && onsetFrame == nil) ? .noSpeech : .endOfAudio }
        } else {
            if generated >= budget {
                stop = .budget
            } else if classifier == nil || onsetFrame != nil {
                if generated >= (onsetFrame ?? 0) + lengthCap { stop = .lengthCap }
            } else if classified >= leadInLimit {
                stop = .noSpeech
            }
        }
        plan.observe(row: codes, bufferCount: buffer.count, eosFrame: eosFrame)
        if stop != nil { return (nil, stop) }
        return (plan.next(buffer)?.codes, nil)
    }

    /// Classify every newly complete generated frame until speech starts (frames from the EOS on are not speech).
    private mutating func classifyCompleteFrames() {
        guard let classifier, onsetFrame == nil else { return }
        while prefill + classified + nCodebooks <= buffer.count {
            let g = classified
            if let e = eosFrame, g >= e { return }
            classified += 1
            let frame = (0..<nCodebooks).map { buffer[prefill + g + $0][$0] }
            if !classifier.isSilent(frame) {
                onsetFrame = g
                return
            }
        }
    }

    /// End of the generation: the frames not decoded yet (complete frames capped at EOS), or nil.
    public mutating func finish() -> [[Int32]]? { plan.finish(buffer)?.codes }

    /// Decoded samples with the prefill dropped (`Zonos3StreamPlan.out`).
    public mutating func out(_ raw: [Float]) -> [Float] { plan.out(raw) }
}

/// One segment (sentence) spoken as takes: a take the classifier finds no speech in is regenerated, at most
/// `maxRetries` times. The model and codec are behind the closures (the engine runs the LM + ZAC decoder; tests
/// inject rows), so the retry / hold logic is testable without an asset.
///
/// Nothing of a take is emitted before it is known to hold speech: decoded audio is held (after the amplitude
/// lead-in gate) until the classifier finds the speech onset — or the take is accepted without one (a budget stop,
/// or no classifier) — so a take that is later rejected is never audible.
enum Zonos3SegmentRunner {
    struct Take: Sendable, Equatable {
        var attempt: Int
        var rows: Int
        var onsetFrame: Int?
        var stop: Zonos3SegmentState.Stop
    }

    struct Outcome: Sendable, Equatable {
        /// Every take, in order; the last one's stop decides (`.noSpeech` = every take was rejected, nothing emitted).
        var takes: [Take]
        var stop: Zonos3SegmentState.Stop { takes.last!.stop }
        var rows: Int { takes.reduce(0) { $0 + $1.rows } }
    }

    /// - Parameters:
    ///   - segment: the bookkeeping for a take (reset before each one).
    ///   - trimLeadIn: run decoded audio through a `Zonos3LeadInGate` (off for teacher-forced debug runs).
    ///   - begin: start take `attempt` (fresh model / codec state, prefill, sampler).
    ///   - nextRow: the take's next generated row (sampled from the current logits).
    ///   - advance: feed a row back to the model (called for every row but the last).
    ///   - decode: raw codec samples for frames (`Zonos3SegmentState.out` drops the prefill).
    ///   - flush: the codec stream's raw end-of-stream samples.
    ///   - emit: playable PCM, in order.
    static func run(
        isolation: isolated (any Actor)? = #isolation,
        segment: Zonos3SegmentState,
        maxRetries: Int,
        trimLeadIn: Bool,
        begin: (_ attempt: Int) async throws -> Void,
        nextRow: () async throws -> [Int32],
        advance: (_ row: [Int32]) async throws -> Void,
        decode: (_ frames: [[Int32]]) async throws -> [Float],
        flush: () -> [Float],
        emit: (_ pcm: [Float]) async -> Void,
        onTake: (Take) -> Void = { _ in }
    ) async throws -> Outcome {
        var takes: [Take] = []
        var seg = segment
        for attempt in 0...max(0, maxRetries) {
            seg.reset()
            try await begin(attempt)
            var gate = Zonos3LeadInGate()
            var held: [Float] = []
            var stop: Zonos3SegmentState.Stop
            while true {
                try Task.checkCancellation()
                let row = try await nextRow()
                let (chunk, stopped) = seg.push(row)
                var pcm: [Float] = []
                if let chunk {
                    pcm = seg.out(try await decode(chunk))
                    if trimLeadIn { pcm = gate.pass(pcm) }
                }
                if seg.hasSpeech {
                    if !held.isEmpty { await emit(held); held = [] }
                    if !pcm.isEmpty { await emit(pcm) }
                } else {
                    held += pcm
                }
                if let stopped { stop = stopped; break }
                try await advance(row)
            }
            let take = Take(attempt: attempt, rows: seg.generated, onsetFrame: seg.onsetFrame, stop: stop)
            takes.append(take)
            onTake(take)
            if stop == .noSpeech { continue }      // rejected: its held audio is dropped unheard
            // accepted: the rest of the frames, then the stream's flush
            var tail: [Float] = []
            if let frames = seg.finish() { tail = seg.out(try await decode(frames)) }
            tail += seg.out(seg.plan.flushCap(flush()))
            if trimLeadIn { tail = gate.pass(tail) }
            held += tail
            if !held.isEmpty { await emit(held) }
            break
        }
        return Outcome(takes: takes)
    }
}

/// Trims a take's silent lead-in: holds decoded samples until the first one louder than `threshold`, then lets
/// through only the last `keep` samples before it and everything after. Takes of short texts often open with
/// 0.7–1.5 s of near-silence (≈ −85 dBFS; speech is −15 to −30), which would otherwise play as dead air (and, with
/// the length cap counted from speech onset, push a "Yes." past 2.5 s). A take that never gets loud emits nothing.
public struct Zonos3LeadInGate: Sendable {
    public let threshold: Float
    public let keep: Int
    public private(set) var isOpen = false
    private var held: [Float] = []

    /// threshold 0.006 ≈ −44 dBFS; keep 0.15 s at 44.1 kHz.
    public init(threshold: Float = 0.006, keep: Int = 6_615) {
        self.threshold = threshold
        self.keep = keep
    }

    public mutating func pass(_ x: [Float]) -> [Float] {
        if isOpen { return x }
        held += x
        guard let i = held.firstIndex(where: { abs($0) > threshold }) else {
            if held.count > keep { held.removeFirst(held.count - keep) }
            return []
        }
        isOpen = true
        let out = Array(held[max(0, i - keep)...])
        held = []
        return out
    }
}
