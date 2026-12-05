// ZONOS3 host sampler — upstream's `zonos3.tts.sampler.sample_tts` for one
// request, per codebook: audio padding never sampled (the only special id left
// is the stop id, EOA), repetition penalty over the last `window` generated rows
// of the first `codebooks` codebooks (logit/p if > 0 else logit·p), temperature,
// top-k (keep logits >= the k-th), softmax, top-p (drop tokens whose preceding
// cumulative mass exceeds p), min-p, renormalize, multinomial draw. Temperature
// <= 0 is greedy (argmax after the penalty).
//
// The draw uses a seeded xoshiro256** stream, so a seed reproduces a take run to
// run (it is not torch's generator: the same seed gives different audio than the
// Python reference).

import Foundation

public struct Zonos3SamplingParams: Sendable, Equatable {
    public var temperature: Double
    public var topK: Int
    public var topP: Double
    public var minP: Double
    public var repetitionPenalty: Double
    public var repetitionWindow: Int
    public var repetitionCodebooks: Int

    public init(temperature: Double, topK: Int, topP: Double, minP: Double,
                repetitionPenalty: Double, repetitionWindow: Int, repetitionCodebooks: Int) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.repetitionWindow = repetitionWindow
        self.repetitionCodebooks = repetitionCodebooks
    }

    /// Upstream defaults (registries/generation.json).
    public static let upstream = Zonos3SamplingParams(
        temperature: 0.75, topK: 80, topP: 0.69, minP: 0, repetitionPenalty: 2.4,
        repetitionWindow: 96, repetitionCodebooks: 6)
}

/// xoshiro256** seeded through splitmix64.
public struct Zonos3RNG: Sendable {
    private var s: (UInt64, UInt64, UInt64, UInt64)

    public init(seed: UInt64) {
        var x = seed
        func splitmix() -> UInt64 {
            x &+= 0x9E37_79B9_7F4A_7C15
            var z = x
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        s = (splitmix(), splitmix(), splitmix(), splitmix())
    }

    @inline(__always) static func rotl(_ x: UInt64, _ k: UInt64) -> UInt64 { (x << k) | (x >> (64 - k)) }

    public mutating func next() -> UInt64 {
        let result = Self.rotl(s.1 &* 5, 7) &* 9
        let t = s.1 << 17
        s.2 ^= s.0; s.3 ^= s.1; s.1 ^= s.2; s.0 ^= s.3
        s.2 ^= t
        s.3 = Self.rotl(s.3, 45)
        return result
    }

    /// Uniform in [0, 1) with 53 bits.
    public mutating func uniform() -> Double { Double(next() >> 11) * (1.0 / 9_007_199_254_740_992.0) }
}

public struct Zonos3Sampler: Sendable {
    public let params: Zonos3SamplingParams
    public let vocab: Int              // 4098 (codes, EOA, pad)
    public let codebookSize: Int       // 4096
    public let padID: Int              // 4097
    public let nCodebooks: Int
    private var rng: Zonos3RNG

    public init(params: Zonos3SamplingParams, seed: UInt64, vocab: Int = 4098, codebookSize: Int = 4096,
                padID: Int = 4097, nCodebooks: Int = 10) {
        self.params = params
        self.vocab = vocab
        self.codebookSize = codebookSize
        self.padID = padID
        self.nCodebooks = nCodebooks
        self.rng = Zonos3RNG(seed: seed)
    }

    /// One row: `logits` [nCodebooks * vocab] (softcapped LM output); `history` the generated rows so far
    /// (codebook columns) for the repetition penalty.
    public mutating func sample(logits: UnsafePointer<Float>, history: [[Int32]]) -> [Int32] {
        let p = params
        let active = (p.repetitionWindow > 0 && p.repetitionPenalty > 1 && p.repetitionCodebooks > 0)
            ? min(p.repetitionWindow, history.count) : 0
        let penalty = Float(max(p.repetitionPenalty, 1))
        var out = [Int32](repeating: 0, count: nCodebooks)
        var row = [Float](repeating: 0, count: vocab)
        var seen = [Bool](repeating: false, count: vocab)
        for cb in 0..<nCodebooks {
            for v in 0..<vocab { row[v] = logits[cb * vocab + v] }
            row[padID] = -.infinity   // padding is never a target; EOA (the stop id) stays
            if active > 0 && cb < min(p.repetitionCodebooks, nCodebooks) {
                for v in 0..<vocab { seen[v] = false }
                for r in (history.count - active)..<history.count {
                    let t = Int(history[r][cb])
                    if t >= 0 && t < codebookSize { seen[t] = true }
                }
                for v in 0..<vocab where seen[v] { row[v] = row[v] > 0 ? row[v] / penalty : row[v] * penalty }
            }
            out[cb] = Int32(draw(&row))
        }
        return out
    }

    private mutating func draw(_ row: inout [Float]) -> Int {
        let p = params
        if p.temperature <= 0 { return argmax(row) }
        let temp = Float(max(p.temperature, 1e-6))
        for v in 0..<row.count { row[v] /= temp }
        let k = p.topK >= 1 ? min(p.topK, row.count) : row.count
        if k < row.count {
            // k-th largest value; ties at the threshold are kept (masked_fill(logits < kth))
            var copy = row
            let kth = Self.kthLargest(&copy, k)
            for v in 0..<row.count where row[v] < kth { row[v] = -.infinity }
        }
        // softmax
        let mx = row.max() ?? 0
        var probs = [Double](repeating: 0, count: row.count)
        var sum = 0.0
        for v in 0..<row.count where row[v] > -.infinity {
            let e = exp(Double(row[v] - mx))
            probs[v] = e
            sum += e
        }
        guard sum > 0 else { return argmax(row) }
        for v in 0..<probs.count { probs[v] /= sum }
        if p.topP > 0 && p.topP < 1 {
            let order = probs.indices.filter { probs[$0] > 0 }.sorted { probs[$0] > probs[$1] }
            var cum = 0.0
            for idx in order {
                let pi = probs[idx]
                if cum > p.topP { probs[idx] = 0 }   // cumsum - p_i > top_p
                cum += pi
            }
            let s = probs.reduce(0, +)
            if s > 0 { for v in 0..<probs.count { probs[v] /= s } }
        }
        if p.minP > 0 {
            let top = probs.max() ?? 0
            for v in 0..<probs.count where probs[v] < p.minP * top { probs[v] = 0 }
            let s = probs.reduce(0, +)
            if s > 0 { for v in 0..<probs.count { probs[v] /= s } }
        }
        let total = probs.reduce(0, +)
        guard total > 0 else { return argmax(row) }
        var u = rng.uniform() * total
        var last = 0
        for v in 0..<probs.count where probs[v] > 0 {
            last = v
            u -= probs[v]
            if u < 0 { return v }
        }
        return last
    }

    private func argmax(_ row: [Float]) -> Int {
        var best = 0
        var bv = -Float.infinity
        for (i, x) in row.enumerated() where x > bv { bv = x; best = i }
        return best
    }

    /// The k-th largest element (1-based), quickselect on a scratch copy.
    static func kthLargest(_ a: inout [Float], _ k: Int) -> Float {
        var lo = 0, hi = a.count - 1
        let target = k - 1
        while lo < hi {
            let pivot = a[(lo + hi) / 2]
            var i = lo, j = hi
            while i <= j {
                while a[i] > pivot { i += 1 }
                while a[j] < pivot { j -= 1 }
                if i <= j { a.swapAt(i, j); i += 1; j -= 1 }
            }
            if target <= j { hi = j } else if target >= i { lo = i } else { return a[target] }
        }
        return a[target]
    }
}
