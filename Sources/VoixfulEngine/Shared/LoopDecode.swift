// Host side of the v2 "whole greedy decode in one dispatch" graphs (Granite
// Speech 5 `decode_g5_<F>`, Qwen3-ASR `decode_q3_<W>`): the graph returns the
// token stream it decoded; the host replays the 0.x step loop's stop rules over
// it, so the result is exactly what the 0.x loop would have kept.

import CoreAI
import Foundation

enum LoopDecode {
    /// The 0.x decode loop's stop rules over an already-decoded stream: stop at an
    /// end token or after `maxNew` tokens; on a sustained period-1..3 cycle over the
    /// last 32 kept tokens keep one copy of the cycle. The graphs stop at the same
    /// points, so `stream` always reaches as far as this replay needs.
    static func replayGreedy(_ stream: [Int32], eos: Set<Int32>, maxNew: Int) -> [Int32] {
        var ids: [Int32] = []
        let repeatWindow = 32
        for tok in stream {
            if ids.count >= maxNew || eos.contains(tok) { break }
            if ids.count >= repeatWindow {
                let tail = Array(ids.suffix(repeatWindow))
                for period in 1...3
                where (period..<repeatWindow).allSatisfy({ tail[$0] == tail[$0 - period] }) {
                    return Array(ids.dropLast(repeatWindow - period))
                }
            }
            ids.append(tok)
        }
        return ids
    }

    /// Read `seq[:n]` from a loop function's outputs.
    static func tokens(_ out: inout InferenceFunction.Outputs) throws -> [Int32] {
        guard let seqND = out.remove("seq")?.ndArray, let nND = out.remove("n")?.ndArray else {
            throw ASRError.missingOutput("seq/n")
        }
        let n = nND.view(as: Int32.self).withUnsafePointer { p, _, _ in Int(p[0]) }
        return seqND.view(as: Int32.self).withUnsafePointer { p, shape, strides in
            (0..<min(n, shape[0])).map { p[$0 * strides[0]] }
        }
    }
}
