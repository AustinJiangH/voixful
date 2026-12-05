// ZAC-1 decoder, host half: the streaming two-branch centered iSTFT + linear FIR
// mixer (44160 Hz) and the 44160 -> 44100 Hz sinc resampler. A port of upstream's
// `zonos3.codec.stream_host` (itself a port of the ggml/web servers' head_push /
// ola_finalize / mix_emit / head_flush / resample). Fed the iSTFT head's branch
// outputs [cols, n_fft + 2] (log-magnitude for n_fft/2+1 bins, then phase) chunk
// by chunk; returns only samples that are final. After F code frames the stream
// has emitted 2940·F − 1470 samples; `flush()` brings it to 2940·F.
//
// The inverse real FFT (n_fft 736 / 2208: not vDSP-friendly lengths) is one sgemm
// against a precomputed real-IDFT basis with the periodic Hann window folded in.

import Accelerate
import Foundation

struct Zonos3IstftStream {
    struct Branch {
        let n: Int
        let bins: Int
        let basis: [Float]          // [2*bins, n]: rows = cos terms, then -sin terms; window folded in
        let w2: [Float]             // window^2 [n]
        var ola: [Float] = []
        var env: [Float] = []
        var olaBase = 0
    }

    private(set) var branches: [Branch]
    let hop: Int
    let mixer: [[Float]]            // [2][K]
    let maxLogMag: Float
    let K: Int
    let h: Int
    private var mixIn: [[Float]]    // per branch; index 0 sits at absolute mixBase
    private var mixBase = 0
    private var mixNext = 0
    private(set) var frames = 0
    private var done = false

    init(nFFTs: [Int], hop: Int, mixer: [[Float]], maxLogMag: Float) {
        precondition(nFFTs.count == 2 && mixer.count == 2)
        self.hop = hop
        self.mixer = mixer
        self.maxLogMag = maxLogMag
        self.K = mixer[0].count
        self.h = (K - 1) / 2
        self.branches = nFFTs.map { n in
            let bins = n / 2 + 1
            var window = [Double](repeating: 0, count: n)
            for t in 0..<n { window[t] = 0.5 - 0.5 * cos(2 * Double.pi * Double(t) / Double(n)) }  // periodic Hann
            var basis = [Float](repeating: 0, count: 2 * bins * n)
            for k in 0..<bins {
                let scale = (k == 0 || k == n / 2) ? 1.0 : 2.0
                for t in 0..<n {
                    let ang = 2 * Double.pi * Double(k) * Double(t) / Double(n)
                    basis[k * n + t] = Float(scale * cos(ang) / Double(n) * window[t])
                    basis[(bins + k) * n + t] = Float(-scale * sin(ang) / Double(n) * window[t])
                }
            }
            return Branch(n: n, bins: bins, basis: basis, w2: window.map { Float($0 * $0) })
        }
        self.mixIn = [[Float](repeating: 0, count: h), [Float](repeating: 0, count: h)]
    }

    /// One chunk of head frames: `y[i]` is [cols, n_i + 2] row-major (log-mag | phase).
    mutating func push(_ y0: [Float], _ y1: [Float], cols: Int) -> [Float] {
        precondition(!done, "istft: push after flush")
        guard cols > 0 else { return [] }
        for (i, y) in [y0, y1].enumerated() {
            let n = branches[i].n, bins = branches[i].bins
            precondition(y.count == cols * (n + 2))
            // spectrum -> [re | im] rows [cols, 2*bins]
            var spec = [Float](repeating: 0, count: cols * 2 * bins)
            for c in 0..<cols {
                let base = c * (n + 2)
                for k in 0..<bins {
                    let mag = expf(min(y[base + k], maxLogMag))
                    let ph = y[base + bins + k]
                    spec[c * 2 * bins + k] = mag * cosf(ph)
                    spec[c * 2 * bins + bins + k] = (k == 0 || k == bins - 1) ? 0 : mag * sinf(ph)
                }
            }
            var frm = [Float](repeating: 0, count: cols * n)
            branches[i].basis.withUnsafeBufferPointer { b in
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(cols), Int32(n), Int32(2 * bins),
                            1, spec, Int32(2 * bins), b.baseAddress, Int32(n), 0, &frm, Int32(n))
            }
            // overlap-add this chunk's frames at hop spacing (+ window-envelope)
            let r = n / hop
            let span = (cols + r - 1) * hop
            let o = frames * hop - branches[i].olaBase
            let need = o + span
            if branches[i].ola.count < need {
                let grow = need - branches[i].ola.count
                branches[i].ola += [Float](repeating: 0, count: grow)
                branches[i].env += [Float](repeating: 0, count: grow)
            }
            let w2 = branches[i].w2
            var olaBuf = branches[i].ola, envBuf = branches[i].env
            branches[i].ola = []
            branches[i].env = []
            olaBuf.withUnsafeMutableBufferPointer { ola in
                envBuf.withUnsafeMutableBufferPointer { env in
                    for c in 0..<cols {
                        let dst = o + c * hop
                        frm.withUnsafeBufferPointer { f in
                            vDSP_vadd(f.baseAddress! + c * n, 1, ola.baseAddress! + dst, 1,
                                      ola.baseAddress! + dst, 1, vDSP_Length(n))
                        }
                        vDSP_vadd(w2, 1, env.baseAddress! + dst, 1, env.baseAddress! + dst, 1, vDSP_Length(n))
                    }
                }
            }
            branches[i].ola = olaBuf
            branches[i].env = envBuf
        }
        frames += cols
        for i in 0..<2 { finalize(i, upTo: frames * hop) }
        return mixEmit()
    }

    /// End of stream: every sample < frames·hop is final; the mixer sees h zeros after the last one.
    mutating func flush() -> [Float] {
        guard !done, frames > 0 else { return [] }
        done = true
        let L = frames * hop
        for i in 0..<2 {
            finalize(i, upTo: branches[i].olaBase + branches[i].ola.count)
            let keep = h + L - mixBase
            var m = mixIn[i]
            if m.count >= keep { m = Array(m[0..<keep]) } else { m += [Float](repeating: 0, count: keep - m.count) }
            mixIn[i] = m + [Float](repeating: 0, count: h)
        }
        return mixEmit()
    }

    /// Moves overlap-add positions [olaBase, pf) of branch i into the mixer input, dropping the centre padding.
    private mutating func finalize(_ i: Int, upTo pf: Int) {
        let n = pf - branches[i].olaBase
        guard n > 0 else { return }
        let skip = min(n, max(0, branches[i].n / 2 - branches[i].olaBase))
        if n > skip {
            var seg = [Float](repeating: 0, count: n - skip)
            branches[i].ola.withUnsafeBufferPointer { ola in
                branches[i].env.withUnsafeBufferPointer { env in
                    vDSP_vdiv(env.baseAddress! + skip, 1, ola.baseAddress! + skip, 1, &seg, 1, vDSP_Length(n - skip))
                }
            }
            mixIn[i] += seg
        }
        branches[i].ola.removeFirst(min(n, branches[i].ola.count))
        branches[i].env.removeFirst(min(n, branches[i].env.count))
        branches[i].olaBase = pf
    }

    /// y[m] = Σ_c Σ_k mixer[c][k] · mixIn_c[m + k] for every m whose taps are available.
    private mutating func mixEmit() -> [Float] {
        let m1 = min(mixIn[0].count, mixIn[1].count) + mixBase - K + 1
        guard m1 > mixNext else { return [] }
        let count = m1 - mixBase
        var y = [Float](repeating: 0, count: count)
        for c in 0..<2 {
            var part = [Float](repeating: 0, count: count)
            mixIn[c].withUnsafeBufferPointer { src in
                mixer[c].withUnsafeBufferPointer { taps in
                    vDSP_conv(src.baseAddress!, 1, taps.baseAddress!, 1, &part, 1, vDSP_Length(count), vDSP_Length(K))
                }
            }
            vDSP_vadd(y, 1, part, 1, &y, 1, vDSP_Length(count))
        }
        for c in 0..<2 { mixIn[c].removeFirst(count) }
        mixBase = m1
        mixNext = m1
        return y
    }
}

/// Streaming torchaudio sinc resampler: out[n·new + i] = Σ_k kernel[i][k] · x[n·orig + k − width].
struct Zonos3Resampler {
    let orig: Int, new: Int, width: Int
    let kl: Int
    let kernel: [Float]             // [new, kl]
    private var buf: [Float] = []
    private var base = 0
    private var nIn = 0
    private var nextBlock = 0

    init(kernel: [Float], orig: Int, new: Int, width: Int) {
        self.orig = orig
        self.new = new
        self.width = width
        self.kl = 2 * width + orig
        precondition(kernel.count == new * kl, "resampler kernel shape")
        self.kernel = kernel
    }

    mutating func push(_ x: [Float]) -> [Float] {
        buf += x
        nIn += x.count
        return run(flush: false)
    }

    mutating func flush() -> [Float] { run(flush: true) }

    private mutating func run(flush: Bool) -> [Float] {
        let O = orig, N = new, W = width, KL = kl
        var end: Int
        var total = 0
        if flush {
            total = (N * nIn + O - 1) / O
            end = (total + N - 1) / N
        } else {
            let reach = nIn + W - KL
            end = reach >= 0 ? reach / O + 1 : 0
        }
        var out: [Float] = []
        if end > nextBlock {
            let blocks = end - nextBlock
            let lo = nextBlock * O - W
            // windows [blocks, KL] starting at lo + b*O (zero outside [0, nIn))
            var win = [Float](repeating: 0, count: blocks * KL)
            for b in 0..<blocks {
                let start = lo + b * O
                for k in 0..<KL {
                    let a = start + k
                    if a >= 0 && a < nIn { win[b * KL + k] = buf[a - base] }
                }
            }
            var y = [Float](repeating: 0, count: blocks * N)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(blocks), Int32(N), Int32(KL),
                        1, win, Int32(KL), kernel, Int32(KL), 0, &y, Int32(N))
            if flush { y = Array(y[0..<max(0, min(y.count, total - nextBlock * N))]) }
            out = y
            nextBlock = end
        }
        let keepFrom = min(nIn, max(0, nextBlock * O - W))
        if keepFrom > base {
            buf.removeFirst(keepFrom - base)
            base = keepFrom
        }
        return out
    }
}
