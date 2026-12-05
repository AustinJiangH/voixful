// One generation's bookkeeping, kept apart from the engine so the stop logic and the per-segment reset are
// unit-testable without an asset.

import Foundation

/// One generation's row bookkeeping (a fresh value per text segment and per take, so nothing carries over): the
/// delayed-row buffer, EOS detection + the n_codebooks + 1 row countdown after it, speech onset (upstream's silence
/// classifier), the frame limits and the streaming decode plan. The engine feeds it sampled rows; it says what to
/// decode and when, and why the generation stopped.
public struct Zonos3SegmentState: Sendable {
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
    public let lengthCap: Int
    /// Generated rows the context allows.
    public let budget: Int
    /// Silent generated frames allowed before speech starts (with a classifier).
    public let leadInLimit: Int
    public let classifier: Zonos3SilenceClassifier?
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
        self.plan = plan
        self.buffer = prefillRows.map { Array($0.prefix(nCodebooks)) }
    }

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
            countdown -= 1
            if countdown == 0 { stop = (classifier != nil && onsetFrame == nil) ? .noSpeech : .endOfAudio }
        }
        if stop == nil {
            if generated >= budget {
                stop = eosFrame != nil ? .endOfAudio : .budget
            } else if classifier == nil || onsetFrame != nil {
                if generated >= (onsetFrame ?? 0) + lengthCap { stop = eosFrame != nil ? .endOfAudio : .lengthCap }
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
