// NeMo-exact log-mel front end for the v2 Nemotron assets.
//
// The v2 converter (convert/nemotron-streaming `convert_v2`) writes NeMo's own
// STFT window and mel filterbank into the asset (`mel.json` + `mel.bin`), so
// this reproduces `FilterbankFeatures.forward` frame for frame: pre-emphasis
// 0.97, `torch.stft(center=True, pad_mode="constant")` (n_fft/2 zeros before
// the first and after the last sample), |X|^2, filterbank, log(x + 2^-24), no
// normalization. Streaming and batch produce the same frames: a frame is
// emitted as soon as the samples under its window exist, and `finish()`
// supplies the trailing zero padding (NeMo emits floor(N / hop) + 1 frames).
//
// The legacy assets keep using `MelExtractor` (window left-aligned, no
// centering pad) — that path is unchanged.

import Accelerate
import Foundation

final class NemotronMel {
    let nMels: Int
    let hop: Int
    private let nFFT: Int
    private let winLength: Int
    private let preemph: Float
    private let logGuard: Float
    /// STFT window zero-padded and centered to n_fft (torch.stft convention).
    private let window: [Float]
    /// [nMels × (nFFT/2 + 1)] row-major.
    private let fb: [Float]
    private let nBins: Int
    private let fftSetup: FFTSetup
    private let log2n: vDSP_Length

    // Streaming state, in "padded" sample coordinates (n_fft/2 zeros first).
    private var padded: [Float] = []
    private var paddedBase = 0          // padded index of padded[0]
    private var samplesIn = 0           // raw samples seen
    private var lastRaw: Float = 0
    private(set) var framesOut = 0

    init?(assetURL: URL) {
        guard let jd = try? Data(contentsOf: assetURL.appendingPathComponent("mel.json")),
              let j = try? JSONSerialization.jsonObject(with: jd) as? [String: Any],
              (j["format"] as? Int) == 1,
              let nFFT = j["n_fft"] as? Int, let hop = j["hop_length"] as? Int,
              let win = j["win_length"] as? Int, let nMels = j["n_mels"] as? Int,
              let blob = try? Data(contentsOf: assetURL.appendingPathComponent("mel.bin"))
        else { return nil }
        let nBins = nFFT / 2 + 1
        guard blob.count == (win + nMels * nBins) * 4, nFFT.nonzeroBitCount == 1,
              (j["center_pad"] as? String) == "constant" else { return nil }
        let floats: [Float] = blob.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.nFFT = nFFT; self.hop = hop; self.winLength = win; self.nMels = nMels; self.nBins = nBins
        self.preemph = Float((j["preemph"] as? Double) ?? 0.97)
        self.logGuard = Float((j["log_zero_guard"] as? Double) ?? pow(2.0, -24.0))
        var w = [Float](repeating: 0, count: nFFT)
        let off = (nFFT - win) / 2
        for i in 0..<win { w[off + i] = floats[i] }
        self.window = w
        self.fb = Array(floats[win...])
        let l2 = vDSP_Length(log2(Double(nFFT)).rounded())
        guard let setup = vDSP_create_fftsetup(l2, FFTRadix(kFFTRadix2)) else { return nil }
        self.fftSetup = setup
        self.log2n = l2
        reset()
    }

    deinit { vDSP_destroy_fftsetup(fftSetup) }

    func reset() {
        padded = [Float](repeating: 0, count: nFFT / 2)
        paddedBase = 0
        samplesIn = 0
        lastRaw = 0
        framesOut = 0
    }

    /// Append audio; returns the newly complete frames, frame-major [T × nMels].
    func push(_ x: [Float]) -> [Float] {
        if !x.isEmpty {
            var pe = [Float](repeating: 0, count: x.count)
            pe[0] = samplesIn == 0 ? x[0] : x[0] - preemph * lastRaw
            for i in 1..<x.count { pe[i] = x[i] - preemph * x[i - 1] }
            lastRaw = x[x.count - 1]
            samplesIn += x.count
            padded.append(contentsOf: pe)
        }
        // A frame t reads padded[t*hop ..< t*hop + nFFT]; only the window's
        // nonzero span must exist, but requiring the full n_fft keeps it simple
        // and exact (the tail beyond the window is multiplied by zero).
        let available = paddedBase + padded.count
        var n = 0
        while (framesOut + n) * hop + nFFT <= available { n += 1 }
        return emit(n)
    }

    /// End of utterance: NeMo's trailing n_fft/2 zeros, then every frame up to
    /// floor(samples / hop) + 1 in total.
    func finish() -> [Float] {
        let total = samplesIn / hop + 1
        let needed = (total - 1) * hop + nFFT - paddedBase
        if padded.count < needed { padded.append(contentsOf: [Float](repeating: 0, count: needed - padded.count)) }
        return emit(max(0, total - framesOut))
    }

    /// Whole clip at once (batch path) — identical frames to push + finish.
    func extractAll(_ x: [Float]) -> [Float] {
        reset()
        var out = push(x)
        out.append(contentsOf: finish())
        return out
    }

    private func emit(_ n: Int) -> [Float] {
        guard n > 0 else { return [] }
        var out = [Float](repeating: 0, count: n * nMels)
        let half = nFFT / 2
        var frame = [Float](repeating: 0, count: nFFT)
        var re = [Float](repeating: 0, count: half)
        var im = [Float](repeating: 0, count: half)
        var power = [Float](repeating: 0, count: nBins)
        var mags = [Float](repeating: 0, count: half)
        for f in 0..<n {
            let start = (framesOut + f) * hop - paddedBase
            padded.withUnsafeBufferPointer { src in
                vDSP_vmul(src.baseAddress! + start, 1, window, 1, &frame, 1, vDSP_Length(nFFT))
            }
            re.withUnsafeMutableBufferPointer { rp in
                im.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    frame.withUnsafeBufferPointer { fp in
                        fp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: half) {
                            vDSP_ctoz($0, 2, &split, 1, vDSP_Length(half))
                        }
                    }
                    vDSP_fft_zrip(fftSetup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                    vDSP_zvmags(&split, 1, &mags, 1, vDSP_Length(half))
                    // zrip packs DC in realp[0] and Nyquist in imagp[0]; its output is
                    // 2x the DFT, so power is 4x: undo with 0.25.
                    power[0] = rp[0] * rp[0]
                    power[half] = ip[0] * ip[0]
                    for k in 1..<half { power[k] = mags[k] }
                }
            }
            var quarter: Float = 0.25
            vDSP_vsmul(power, 1, &quarter, &power, 1, vDSP_Length(nBins))
            out.withUnsafeMutableBufferPointer { op in
                let dst = op.baseAddress! + f * nMels
                vDSP_mmul(fb, 1, power, 1, dst, 1, vDSP_Length(nMels), 1, vDSP_Length(nBins))
                var g = logGuard
                vDSP_vsadd(dst, 1, &g, dst, 1, vDSP_Length(nMels))
                var cnt = Int32(nMels)
                vvlogf(dst, dst, &cnt)
            }
        }
        framesOut += n
        // Drop samples no later frame needs.
        let keepFrom = framesOut * hop - paddedBase
        if keepFrom > 4096 {
            padded.removeFirst(keepFrom)
            paddedBase += keepFrom
        }
        return out
    }
}
