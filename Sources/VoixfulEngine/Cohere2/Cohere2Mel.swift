// Cohere Transcribe 2 log-mel front end (host, Accelerate).
//
// A line-for-line port of transformers' `CohereAsrFeatureExtractor` with
// `dither = 0` (NeMo's behaviour; see convert/cohere-transcribe-2/README.md):
//
//   1. pre-emphasis y[0] = x[0], y[i] = x[i] - 0.97 x[i-1]
//   2. torch.stft(n_fft 512, hop 160, win 400, center=True, pad_mode="constant"):
//      zero padding (NOT reflect — the shared `MelExtractor` reflects, which is
//      why this backend has its own front end), symmetric Hann(400) centred in
//      the 512-sample frame
//   3. power |X|^2, slaney mel filterbank (shipped in the asset as
//      `mel_filters.f32` so it is exactly the processor's), log(x + 2^-24)
//   4. per-feature normalization over the `samples / 160` valid frames (mean,
//      unbiased std, + 1e-5)
//
// The converter's `reference.host_mel` is the numpy twin of this file; parity.py
// checks it against the processor (max |diff| ~1e-4 on the upstream clips).

import Accelerate
import Foundation

struct Cohere2Mel {
    let nMels: Int
    let nFFT: Int
    let winLength: Int
    let hop: Int
    let preemphasis: Float
    private let filters: [Float]      // row-major [nMels, nFFT/2 + 1]
    private let window: [Float]       // symmetric Hann, winLength
    private let nBins: Int
    private let log2n: vDSP_Length

    static let logGuard: Float = 1.0 / Float(1 << 24)   // 2^-24
    static let normEps: Float = 1e-5

    init(filtersURL: URL, nMels: Int, nFFT: Int, winLength: Int, hop: Int, preemphasis: Float) throws {
        self.nMels = nMels
        self.nFFT = nFFT
        self.winLength = winLength
        self.hop = hop
        self.preemphasis = preemphasis
        self.nBins = nFFT / 2 + 1
        precondition(nFFT.nonzeroBitCount == 1 && winLength <= nFFT)
        self.log2n = vDSP_Length(nFFT.trailingZeroBitCount)
        let count = nMels * (nFFT / 2 + 1)
        let data = try Data(contentsOf: filtersURL)
        guard data.count == count * 4 else {
            throw ASRError.modelLoadFailed(
                "mel_filters.f32 has \(data.count) bytes, expected \(count * 4)")
        }
        self.filters = data.withUnsafeBytes { raw in
            (0..<count).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        // torch.hann_window(N, periodic=False): 0.5 - 0.5 cos(2 pi n / (N - 1)).
        self.window = (0..<winLength).map {
            Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / Double(winLength - 1)))
        }
    }

    /// Valid (unpadded) mel frames for `samples` audio samples: the processor's
    /// `(len + n_fft//2*2 - n_fft) // hop`.
    func validFrames(samples: Int) -> Int { samples / hop }

    /// Peak |sample| below which a clip is digital silence (below half a 16-bit LSB).
    static let digitalSilencePeak: Float = 1e-6

    /// Normalized log-mel for the valid frames, row-major [nMels, frames].
    /// Returns nil when there are fewer than 2 valid frames (std undefined) or
    /// the clip is digital silence. On exact zeros every mel bin is constant:
    /// the processor's float32 statistics then leave a rounding residue (a
    /// constant -0.276 feature) where this port yields exact 0, and the model
    /// hallucinates a sentence on all-zero features (Nano, measured) while
    /// upstream returns nothing — so digital silence (e.g. a muted or
    /// permission-denied mic) is treated as no speech, matching upstream.
    func features(_ audio: [Float]) -> (mel: [Float], frames: Int)? {
        let n = audio.count
        let valid = validFrames(samples: n)
        guard valid >= 2 else { return nil }
        var peak: Float = 0
        vDSP_maxmgv(audio, 1, &peak, vDSP_Length(n))
        guard peak >= Self.digitalSilencePeak else { return nil }

        // 1. pre-emphasis
        var pe = [Float](repeating: 0, count: n)
        pe[0] = audio[0]
        for i in 1..<n { pe[i] = audio[i] - preemphasis * audio[i - 1] }

        // 2-3. framed power spectrum -> [valid, nBins]
        guard let setup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else { return nil }
        defer { vDSP_destroy_fftsetup(setup) }
        let half = nFFT / 2
        // Frame t covers padded[t*hop ..< t*hop + nFFT] with nFFT/2 zeros of
        // centre padding, and the window occupies [(nFFT-win)/2, +win) of it, so
        // it reads pe[t*hop - win/2 ... ) — a pure shift inside the zero-padded
        // frame, which leaves |X| unchanged; we place the windowed samples at
        // offset 0 of the FFT buffer.
        let lead = nFFT / 2 - (nFFT - winLength) / 2
        var power = [Float](repeating: 0, count: valid * nBins)
        var buf = [Float](repeating: 0, count: nFFT)
        var re = [Float](repeating: 0, count: half)
        var im = [Float](repeating: 0, count: half)
        var mags = [Float](repeating: 0, count: half)
        for t in 0..<valid {
            let start = t * hop - lead
            for i in 0..<nFFT { buf[i] = 0 }
            for i in 0..<winLength {
                let s = start + i
                if s >= 0 && s < n { buf[i] = pe[s] * window[i] }
            }
            re.withUnsafeMutableBufferPointer { rp in
                im.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    buf.withUnsafeBufferPointer { b in
                        b.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: half) {
                            vDSP_ctoz($0, 2, &split, 1, vDSP_Length(half))
                        }
                    }
                    vDSP_fft_zrip(setup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                    vDSP_zvmags(&split, 1, &mags, 1, vDSP_Length(half))
                    // zrip packs DC in realp[0] and Nyquist in imagp[0]; its output
                    // is 2x the DFT (4x in power).
                    let row = t * nBins
                    power[row] = rp[0] * rp[0] * 0.25
                    power[row + half] = ip[0] * ip[0] * 0.25
                    for k in 1..<half { power[row + k] = mags[k] * 0.25 }
                }
            }
        }

        // mel = power [valid, nBins] x filters^T [nBins, nMels] -> [valid, nMels]
        var melTF = [Float](repeating: 0, count: valid * nMels)
        power.withUnsafeBufferPointer { p in
            filters.withUnsafeBufferPointer { f in
                melTF.withUnsafeMutableBufferPointer { m in
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                Int32(valid), Int32(nMels), Int32(nBins), 1,
                                p.baseAddress!, Int32(nBins), f.baseAddress!, Int32(nBins),
                                0, m.baseAddress!, Int32(nMels))
                }
            }
        }
        for i in 0..<melTF.count { melTF[i] = logf(melTF[i] + Self.logGuard) }

        // 4. per-feature normalization over the valid frames; transpose to [nMels, valid]
        var out = [Float](repeating: 0, count: nMels * valid)
        for m in 0..<nMels {
            var sum: Double = 0
            for t in 0..<valid { sum += Double(melTF[t * nMels + m]) }
            let mean = sum / Double(valid)
            var sq: Double = 0
            for t in 0..<valid {
                let d = Double(melTF[t * nMels + m]) - mean
                sq += d * d
            }
            let std = Float((sq / Double(valid - 1)).squareRoot())
            let meanF = Float(mean)
            let inv = 1 / (std + Self.normEps)
            for t in 0..<valid { out[m * valid + t] = (melTF[t * nMels + m] - meanF) * inv }
        }
        return (out, valid)
    }
}
