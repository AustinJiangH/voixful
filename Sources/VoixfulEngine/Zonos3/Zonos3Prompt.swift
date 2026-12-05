// ZONOS3 prompt layout, delay pattern and the streaming decode schedule — ports
// of upstream `zonos3.tts.prompt` / `zonos3.tts.plan.prompt_rows` (embedding
// speaker mode), `zonos3.tts.delay` and `zonos3.tts.stream.PrefixDecoder`.
//
// Prompt rows (each row = 10 audio columns + 1 text column):
//   [speaker row][loudness][fmax][speaking_rate] BOS text… EOS [silence × 3, sheared]
// The speaker and condition rows are all-pad rows whose summed embedding the host
// replaces (speaker: the voice's pre-projected row; condition i: table i[bucket]).

import Foundation

public enum Zonos3Prompt {
    public typealias Row = [Int32]

    public struct Layout: Sendable, Equatable {
        public var rows: [Row]
        public var speakerRow: Int          // 0
        public var conditionStart: Int      // 1
        public var conditionCount: Int      // 3
        public var prefillRows: Int         // silence rows at the end
    }

    /// The prompt for text ids (BOS … EOS already applied).
    public static func layout(textIDs: [Int], nCodebooks: Int = 10, audioPad: Int32 = 4097,
                              textPad: Int32 = 8196, conditionCount: Int = 3, silenceFrame: [Int],
                              silenceFrames: Int = 3) -> Layout {
        let pad = Row(repeating: audioPad, count: nCodebooks) + [textPad]
        var rows: [Row] = [pad]                                     // speaker slot
        rows += Array(repeating: pad, count: conditionCount)        // condition rows
        for id in textIDs { rows.append(Row(repeating: audioPad, count: nCodebooks) + [Int32(id)]) }
        rows += silenceRows(frame: silenceFrame, frames: silenceFrames, audioPad: audioPad, textPad: textPad)
        return Layout(rows: rows, speakerRow: 0, conditionStart: 1, conditionCount: conditionCount,
                      prefillRows: silenceFrames)
    }

    /// `silence_rows_from_codes`: `frames` copies of one frame, sheared (row t, column c holds frame t − c when
    /// t − c ≥ 0, else padding), only the first `frames` rows (no flushed tail), text column = text pad.
    public static func silenceRows(frame: [Int], frames: Int, audioPad: Int32, textPad: Int32) -> [Row] {
        (0..<frames).map { t in
            frame.indices.map { c in t - c >= 0 ? Int32(frame[c]) : audioPad } + [textPad]
        }
    }

    /// `shear`: undelayed frames [T, C] -> delayed rows [C − 1 + T, C] (column j shifted down by j), first T rows
    /// kept (the training layout before the flush).
    public static func shear(_ frames: [[Int32]], pad: Int32) -> [[Int32]] {
        guard let C = frames.first?.count else { return [] }
        let T = frames.count
        return (0..<(T + C - 1)).map { r in (0..<C).map { j in
            let f = r - j
            return f >= 0 && f < T ? frames[f][j] : pad
        } }
    }

    /// `undelay_window`: undelayed frames [start, end) of the delayed rows (row r holds codebook j of frame r − j);
    /// cells past the buffer are `pad`.
    public static func undelay(_ buffer: [[Int32]], start: Int, end: Int, nCodebooks: Int = 10,
                               pad: Int32 = 4097) -> [[Int32]] {
        (start..<end).map { f in (0..<nCodebooks).map { j in
            let r = f + j
            return r < buffer.count ? buffer[r][j] : pad
        } }
    }

    /// Speaking-rate condition bucket of a rate in UTF-8 bytes per second (bisect_right over the edges).
    public static func bucket(of value: Double, edges: [Double]) -> Int {
        var lo = 0, hi = edges.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if value < edges[mid] { hi = mid } else { lo = mid + 1 }
        }
        return lo
    }
}

/// `zonos3.tts.stream.PrefixDecoder` (+ StreamDecoder's EOS tracking): which code frames to decode when, so the
/// codec stream decodes [silence prefill | generated] from frame 0 in chunks ramping 1, 2, 4, 8, 15, 15, …; the
/// prefill samples are dropped. Early partial-frame decode (`codebooks` < n) for the first chunk only: a frame
/// becomes decodable once its first `codebooks` codebooks arrived; its missing residual codes go to the codec as −1.
public struct Zonos3StreamPlan: Sendable, Equatable {
    public let nCodebooks: Int
    public let pad: Int32
    public let prefill: Int
    public let hop: Int
    public let firstChunk: Int
    public let chunk: Int
    public let codebooks: Int
    public let firstOnly: Bool
    public private(set) var emitted: Int
    public private(set) var decodedFrames = 0     // frames the codec stream has consumed
    public private(set) var eos: Int? = nil       // stream units (prefill included)
    private(set) var skip: Int                     // raw samples still to drop
    private(set) var produced = 0

    public init(nCodebooks: Int = 10, pad: Int32 = 4097, prefill: Int, hop: Int = 2940, firstChunk: Int = 1,
                chunk: Int = 15, codebooks: Int = 1, firstOnly: Bool = true) {
        self.nCodebooks = nCodebooks
        self.pad = pad
        self.prefill = prefill
        self.hop = hop
        self.firstChunk = firstChunk
        self.chunk = chunk
        self.codebooks = codebooks
        self.firstOnly = firstOnly
        self.emitted = prefill
        self.skip = prefill * hop
    }

    /// Record a generated row's EOS evidence (`eosFrame`: the generator's aligned EOS frame in generated rows).
    public mutating func observe(row: [Int32], bufferCount: Int, eosFrame: Int?) {
        var candidates: [Int] = []
        if let e = eosFrame { candidates.append(max(0, e) + prefill) }
        if let maxCol = row.indices.filter({ row[$0] == pad - 1 }).max() {
            candidates.append(max(0, bufferCount - 1 - maxCol))
        }
        if let observed = candidates.min() { eos = min(eos ?? observed, observed) }
    }

    /// Complete (undelayable, pre-EOS) frames.
    public func target(bufferCount: Int) -> Int {
        let t = bufferCount - (nCodebooks - 1)
        return eos.map { min(t, $0) } ?? t
    }

    func need() -> Int { min(chunk, firstChunk + emitted - prefill) }

    func ready(_ buffer: [[Int32]], complete: Int) -> Int {
        if codebooks >= nCodebooks || (firstOnly && emitted > prefill) { return complete }
        var r = buffer.count - (codebooks - 1)
        if let e = eos { r = min(r, e) }
        while r > max(complete, emitted) && Int(buffer[r - 1][0]) >= Int(pad) - 1 { r -= 1 }
        return r
    }

    /// The next chunk's frames to decode now (start, end), or nil.
    public mutating func next(_ buffer: [[Int32]]) -> (codes: [[Int32]], frames: Int)? {
        let decodable = ready(buffer, complete: target(bufferCount: buffer.count))
        guard decodable - emitted >= need(), decodable > emitted else { return nil }
        return take(buffer, end: decodable)
    }

    /// End of stream: the remaining frames up to the target (complete frames capped at EOS), or nil.
    public mutating func finish(_ buffer: [[Int32]]) -> (codes: [[Int32]], frames: Int)? {
        let t = target(bufferCount: buffer.count)
        guard t > emitted else { return nil }
        return take(buffer, end: t)
    }

    private mutating func take(_ buffer: [[Int32]], end: Int) -> (codes: [[Int32]], frames: Int) {
        let start = decodedFrames == 0 ? 0 : emitted
        var codes = Zonos3Prompt.undelay(buffer, start: start, end: end, nCodebooks: nCodebooks, pad: pad)
        if codebooks < nCodebooks {
            for i in codes.indices { for j in 1..<nCodebooks where codes[i][j] == pad { codes[i][j] = -1 } }
        }
        emitted = end
        decodedFrames += codes.count
        return (codes, codes.count)
    }

    /// Drop the prefill samples from raw codec output (in order).
    public mutating func out(_ raw: [Float]) -> [Float] {
        produced += raw.count
        let drop = min(raw.count, skip)
        skip -= drop
        return drop == 0 ? raw : Array(raw[drop...])
    }

    /// Cap the flushed tail so nothing past the last emitted frame comes out.
    public func flushCap(_ tail: [Float]) -> [Float] {
        let cap = max(0, emitted * hop - produced)
        return tail.count > cap ? Array(tail[0..<cap]) : tail
    }
}

/// The served PCM's output stage (`zonos3.tts.audio.output_pcm`): times the decoder headroom gain, then a soft
/// limiter: samples at or below the knee pass, louder ones bend into full scale.
public struct Zonos3OutputStage: Sendable {
    public let gain: Float
    public let knee: Float

    public init(headroomDB: Double = 3, limitDBFS: Double = -1) {
        gain = Float(pow(10, -headroomDB / 20))
        knee = Float(pow(10, limitDBFS / 20))
    }

    public func apply(_ x: [Float]) -> [Float] {
        let width = 1 - knee
        return x.map { s in
            let y = s * gain
            let a = abs(y)
            guard a > knee else { return y }
            return (y < 0 ? -1 : 1) * (knee + width * tanh((a - knee) / width))
        }
    }
}

